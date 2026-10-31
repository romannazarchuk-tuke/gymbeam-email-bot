"""Final email categories (approved by Roman) and tie-break rules for the classifier prompt."""

from enum import StrEnum


class Category(StrEnum):
    ORDER_STATUS = "order_status"
    ORDER_CANCELLATION = "order_cancellation"
    ORDER_MODIFICATION = "order_modification"
    RETURN_REFUND = "return_refund"
    COMPLAINT = "complaint"
    PRODUCT_QUESTION = "product_question"
    GENERAL_FAQ = "general_faq"
    NON_CUSTOMER = "non_customer"


DEFINITIONS: dict[Category, str] = {
    Category.ORDER_STATUS: "the customer asks where the order is, when it will ship or arrive, or for a tracking number.",
    Category.ORDER_CANCELLATION: "the customer wants to cancel an order.",
    Category.ORDER_MODIFICATION: "the customer wants to change an existing order (address, payment, carrier, items, quantity, size, flavour, invoice details, phone number, add a coupon).",
    Category.RETURN_REFUND: "the customer wants to return goods or asks how returns and refunds work (address, deadline, shipping costs, refund time, courier pickup, exchange).",
    Category.COMPLAINT: "goods arrived damaged, wrong, missing, empty, expired or defective, or the customer asks how to file a complaint.",
    Category.PRODUCT_QUESTION: "questions about a product (composition, flavour, size, usage, dosing, recommendations, allergies, origin).",
    Category.GENERAL_FAQ: "general shop questions not about one order or one product (shipping options and prices, payment methods, stores, opening hours, account, invoices for companies, discounts, newsletter).",
    Category.NON_CUSTOMER: "spam, scams, phishing, and partnership, sponsorship or donation requests. No automatic reply: spam and phishing are archived automatically; partnership, sponsorship, donation and wholesale requests are forwarded to a human.",
}

TIE_BREAK_RULES: list[str] = [
    "Spam and partnership/sponsorship/donation requests are always non_customer.",
    "Goods that arrived damaged, wrong, missing, empty or expired are complaint, even if the customer asks for a refund or exchange.",
    "A return because the customer changed their mind or dislikes the product is return_refund.",
    "If an email mentions both cancelling and changing an order, the final question decides; when unsure, it is escalated.",
    "A product question with health content (allergy, diabetes, dosing, intolerance) stays product_question; health_flag is set separately.",
    "A how-to question about a process with no order number goes to the category of that process (for example \"how do I file a complaint\" is complaint).",
    "Technical website errors go to general_faq and are escalated.",
]
