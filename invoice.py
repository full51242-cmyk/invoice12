import base64
import io
import json
import os

from PIL import Image, UnidentifiedImageError
import streamlit as st
from dotenv import load_dotenv
from groq import APIError, RateLimitError
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

PROMPT = """Extract the invoice details and return only a valid JSON object with exactly
these fields: vendor, invoice_no, date, items, tax, total.
Each item must contain name, qty, and price. Use null for any field that is not
visible in the invoice; do not guess. Use an array for items, even if it is empty.
Do not include markdown or any text outside the JSON object.
If the image is a product page instead of an invoice, put the store name in
vendor, the visible product name and price in items, and set invoice_no, date,
tax, and total to null. Include only details visible in the image.
Return compact JSON with no extra spaces or explanation."""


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


def main() -> None:
    st.set_page_config(
        page_title="Invoice extractor",
        page_icon=":material/receipt_long:",
    )
    load_dotenv()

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
        st.caption("Turn invoice images into structured line items.")

    with st.container(key="invoice_workspace"):
        uploaded_file = st.file_uploader(
            "Upload an invoice image", type="image"
        )

        normalized_image = None
        if uploaded_file is not None:
            try:
                normalized_image = normalize_image(uploaded_file.getvalue())
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.image(
                    normalized_image,
                    caption="Uploaded invoice",
                    alt="Preview of the uploaded invoice",
                    width="stretch",
                )

        if st.button(
            "Extract",
            disabled=normalized_image is None,
            type="primary",
            icon=":material/auto_awesome:",
        ):
            if not os.getenv("GROQ_API_KEY"):
                st.error("GROQ_API_KEY .env file mein set nahi hai.")
                return

            try:
                raw = extract_data(encode_image(normalized_image))
            except RateLimitError:
                st.warning("Limit poori ho gayi, 1 minute baad dobara try karein.")
                return
            except (APIError, ValueError) as exc:
                st.error(f"Invoice extraction failed: {exc}")
                return

            data = parse_json(raw)
            if not data:
                st.error("Model response mein valid JSON invoice data nahi mila.")
                return

            items = data.get("items")
            if not isinstance(items, list):
                st.error("Model response mein items array nahi hai.")
                return

            st.subheader("Items")
            st.dataframe(
                items,
                width="stretch",
                alt="Extracted invoice line items",
            )
            total = data.get("total")
            if total is None:
                estimated_total = 0.0
                for item in items:
                    if not isinstance(item, dict):
                        continue

                    qty = item.get("qty")
                    price = item.get("price")
                    if isinstance(price, str):
                        price = price.replace(",", "").lower().replace("rs", "").strip()
                    try:
                        estimated_total += float(qty) * float(price)
                    except (TypeError, ValueError):
                        continue

                st.metric("Estimated total", estimated_total)
            else:
                st.metric("Total", total)


if __name__ == "__main__":
    main()
