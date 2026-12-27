import base64
import hmac
import io
import json
import os
import time

from PIL import Image, UnidentifiedImageError
import pandas as pd
import pymupdf
import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError
from groq import APIError, RateLimitError
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

PROMPT = """You extract data from one invoice page. Return only JSON with this shape:
{"invoice_number": string|null, "date": string|null, "vendor": string|null,
 "items": [{"description": string, "quantity": number|null, "unit_price": number|null, "amount": number|null}],
 "total": number|null}
Copy values exactly as printed. Use null for anything missing or unreadable. Never
guess or calculate. If a page has only line items or only totals, return what is there."""

MAX_FILES_PER_BATCH = 20
MAX_RATE_LIMIT_RETRIES = 3
RATE_LIMIT_RETRY_DELAY_SECONDS = 60


def normalize_image(image_data: bytes) -> bytes:
    try:
        with Image.open(io.BytesIO(image_data)) as image:
            image.seek(0)
            image.load()
            normalized = image.convert("RGBA")
            output = io.BytesIO()
            normalized.save(output, format="PNG")
    except (
        EOFError,
        Image.DecompressionBombError,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as exc:
        raise ValueError("Uploaded file is not a readable image.") from exc
    return output.getvalue()


def render_pdf_pages(pdf_data: bytes) -> list[bytes]:
    try:
        with pymupdf.open(stream=pdf_data, filetype="pdf") as document:
            if document.needs_pass:
                raise ValueError("Password-protected PDFs are not supported.")
            pages = [
                page.get_pixmap(dpi=150).tobytes("png")
                for page in document
            ]
    except pymupdf.FileDataError as exc:
        raise ValueError("Uploaded file is not a readable PDF.") from exc

    if not pages:
        raise ValueError("Uploaded PDF has no pages.")
    return pages


def encode_image(image_data: bytes) -> str:
    encoded = base64.b64encode(image_data).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def extract_data(image_url: str) -> str:
    # Invoice image ko Groq vision model se extract karo.
    llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0,
        max_tokens=900,
        reasoning_effort="none",
    )
    message = HumanMessage(
        content=[
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
    )
    response = llm.invoke([message])
    if not isinstance(response.content, str):
        raise ValueError("Model returned non-text content.")
    return response.content


def extract_data_with_retries(image_url: str) -> str:
    retries = 0
    while True:
        try:
            return extract_data(image_url)
        except RateLimitError:
            if retries >= MAX_RATE_LIMIT_RETRIES:
                raise
            retries += 1
            time.sleep(RATE_LIMIT_RETRY_DELAY_SECONDS)


def parse_json(raw: str) -> dict:
    # Model ke extra text ke beech JSON object parse karo.
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or start > end:
        return {}
    try:
        result = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return result if isinstance(result, dict) else {}


def dataframe_to_excel(dataframe: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    dataframe.to_excel(output, index=False, engine="openpyxl")
    return output.getvalue()


def page_result_to_rows(file_name: str, page_number: int, result: dict) -> list[dict]:
    items = result["items"] or [None]
    return [
        {
            "file": file_name,
            "page": page_number,
            "invoice_number": result.get("invoice_number"),
            "date": result.get("date"),
            "vendor": result.get("vendor"),
            "description": item.get("description") if item is not None else None,
            "quantity": item.get("quantity") if item is not None else None,
            "unit_price": item.get("unit_price") if item is not None else None,
            "amount": item.get("amount") if item is not None else None,
            "total": result.get("total"),
        }
        for item in items
    ]


def main() -> None:
    st.set_page_config(
        page_title="Invoice extractor",
        page_icon=":material/receipt_long:",
    )
    load_dotenv()
    try:
        app_password = st.secrets["APP_PASSWORD"]
    except (KeyError, StreamlitSecretNotFoundError):
        app_password = os.getenv("APP_PASSWORD")

    if not isinstance(app_password, str) or not app_password:
        st.error("APP_PASSWORD is not configured. Set it in Streamlit secrets or .env.")
        st.stop()

    st.session_state.setdefault("app_authenticated", False)
    if not st.session_state["app_authenticated"]:
        entered_password = st.text_input("Password", type="password")
        if st.button("Log in", type="primary"):
            if hmac.compare_digest(entered_password, app_password):
                st.session_state["app_authenticated"] = True
            else:
                st.error("Incorrect password.")

        if not st.session_state["app_authenticated"]:
            st.stop()

    st.session_state.setdefault("invoice_results", pd.DataFrame())
    st.session_state.setdefault("invoice_results_version", 0)

    st.html(
        """
        <style>
        .st-key-invoice_hero {
            background: linear-gradient(120deg, #f0e9ff 0%, #e6f4ff 52%, #e3fff4 100%);
            border: 1px solid #ded5ff;
            border-radius: 24px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
        }
        .st-key-invoice_workspace {
            background: #ffffff;
            border: 1px solid #e7e2f2;
            border-radius: 22px;
            padding: 1.4rem 1.5rem;
            box-shadow: 0 14px 36px rgba(67, 50, 115, 0.08);
        }
        </style>
        """
    )

    with st.container(key="invoice_hero"):
        st.title("Invoice Extractor", icon=":material/receipt_long:")
        st.caption("Turn invoice images and PDFs into structured line items.")

    with st.container(key="invoice_workspace"):
        uploaded_files = st.file_uploader(
            "Upload invoice images or PDFs",
            type=["image", "application/pdf"],
            accept_multiple_files=True,
        )

        prepared_files = []
        if len(uploaded_files) > MAX_FILES_PER_BATCH:
            st.error(f"Upload no more than {MAX_FILES_PER_BATCH} files per batch.")
        else:
            for uploaded_file in uploaded_files:
                try:
                    uploaded_data = uploaded_file.getvalue()
                    if uploaded_file.name.lower().endswith(".pdf"):
                        images = render_pdf_pages(uploaded_data)
                    else:
                        images = [normalize_image(uploaded_data)]
                except ValueError as exc:
                    prepared_files.append((uploaded_file.name, [], str(exc)))
                    continue

                prepared_files.append((uploaded_file.name, images, None))
                st.image(
                    images[0],
                    caption=(
                        "Page 1 of uploaded PDF"
                        if uploaded_file.name.lower().endswith(".pdf")
                        else "Uploaded invoice"
                    ),
                    alt="Preview of the uploaded invoice",
                    width="stretch",
                )
                if uploaded_file.name.lower().endswith(".pdf") and len(images) > 1:
                    st.caption(f"{uploaded_file.name} contains {len(images)} pages.")

        if st.button(
            "Extract",
            disabled=not uploaded_files or len(uploaded_files) > MAX_FILES_PER_BATCH,
            type="primary",
            icon=":material/auto_awesome:",
        ):
            if not os.getenv("GROQ_API_KEY"):
                st.error("GROQ_API_KEY .env file mein set nahi hai.")
                return

            results = []
            errors = []
            totals = []
            completed_files = 0
            progress = st.progress(0, text="Starting batch...")
            for file_index, (file_name, images, preparation_error) in enumerate(
                prepared_files
            ):
                current_file = file_index + 1
                progress.progress(
                    file_index / len(prepared_files),
                    text=(
                        f"Processing {current_file}/{len(prepared_files)}: "
                        f"{file_name}"
                    ),
                )
                if preparation_error is not None:
                    errors.append(
                        {
                            "file": file_name,
                            "page": None,
                            "error": preparation_error,
                        }
                    )
                    progress.progress(
                        current_file / len(prepared_files),
                        text=f"Processed {current_file}/{len(prepared_files)} files",
                    )
                    continue

                page_results = []
                page_number = None
                try:
                    for page_number, image in enumerate(images, start=1):
                        result = parse_json(
                            extract_data_with_retries(encode_image(image))
                        )
                        if not result:
                            raise ValueError(
                                "Model response mein valid JSON invoice data nahi mila."
                            )
                        if not isinstance(result.get("items"), list):
                            raise ValueError("Model response mein items array nahi hai.")
                        if any(
                            not isinstance(item, dict)
                            for item in result["items"]
                        ):
                            raise ValueError(
                                "Model response items must be JSON objects."
                            )
                        page_results.append(result)
                        totals.append(
                            (
                                file_name,
                                page_number,
                                result.get("invoice_number"),
                                result.get("total"),
                            )
                        )
                except RateLimitError as exc:
                    errors.append(
                        {
                            "file": file_name,
                            "page": page_number,
                            "error": (
                                f"Rate limit persisted after "
                                f"{MAX_RATE_LIMIT_RETRIES} retries: {exc}"
                            ),
                        }
                    )
                except (APIError, ValueError) as exc:
                    errors.append(
                        {"file": file_name, "page": page_number, "error": str(exc)}
                    )
                else:
                    completed_files += 1
                    for page_number, result in enumerate(page_results, start=1):
                        results.extend(
                            page_result_to_rows(file_name, page_number, result)
                        )

                progress.progress(
                    current_file / len(prepared_files),
                    text=f"Processed {current_file}/{len(prepared_files)} files",
                )

            if completed_files:
                st.session_state["invoice_results"] = pd.DataFrame(results)
                st.session_state["invoice_results_version"] += 1

            for file_name, page_number, invoice_number, total in totals:
                invoice_label = (
                    invoice_number
                    if invoice_number is not None
                    else "invoice number unavailable"
                )
                st.metric(
                    f"{file_name} - page {page_number} - {invoice_label}",
                    total if total is not None else "Not available",
                )

            if errors:
                st.subheader("Files or pages that could not be processed")
                st.dataframe(
                    errors,
                    width="stretch",
                    alt="Files and pages that failed extraction, with error details",
                )

        invoice_results = st.session_state["invoice_results"]
        if not invoice_results.empty:
            st.subheader("Review and edit results")
            edited_results = st.data_editor(
                invoice_results.copy(),
                key=(
                    "invoice_results_editor_"
                    f"{st.session_state['invoice_results_version']}"
                ),
                disabled=["file", "page"],
                hide_index=True,
                width="stretch",
                alt="Editable invoice results with source file and page",
            )
            st.download_button(
                "Download edited results (Excel)",
                data=dataframe_to_excel(edited_results),
                file_name="invoice_results.xlsx",
                mime=(
                    "application/vnd.openxmlformats-officedocument."
                    "spreadsheetml.sheet"
                ),
                on_click="ignore",
            )


if __name__ == "__main__":
    main()
