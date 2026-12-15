"""Boutique fictive et contrats de ses neuf outils."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


PositiveId = Annotated[int, Field(gt=0, le=999_999_999_999_999_999)]
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=120, pattern=r"\S")]
DetailText = Annotated[str, StringConstraints(min_length=1, max_length=300, pattern=r"\S")]


class OrderArgs(StrictModel):
    order_id: PositiveId = Field(description="Numeric order identifier")


class ProductArgs(StrictModel):
    product_id: PositiveId = Field(description="Numeric product identifier")


class RefundArgs(OrderArgs):
    reason: DetailText = Field(description="Customer's stated refund reason")


class TicketArgs(StrictModel):
    subject: ShortText = Field(description="Customer's ticket subject")
    description: DetailText = Field(description="Customer's ticket description")


ErrorCode = Literal[
    "invalid_decision", "order_unavailable", "product_not_found", "confirmation_required",
    "order_not_cancellable", "refund_not_eligible", "refund_already_requested", "shipping_pending",
    "duplicate_call", "tool_error", "iteration_limit",
]


class ToolSuccess(StrictModel):
    ok: Literal[True] = True
    data: dict[str, Any]


class ToolFailure(StrictModel):
    ok: Literal[False] = False
    error: ErrorCode


@dataclass
class Order:
    status: str
    product_id: int
    total_cents: int
    tracking_number: str | None = None
    refund_status: str = "not_requested"


class Store:
    """Boutique fictive recréée pour chaque scénario indépendant."""

    def __init__(self):
        self.orders = {
            12345: Order("shipped", 710, 2599, "DEMO-TRK-012345"),
            12346: Order("processing", 711, 3499),
            12347: Order("delivered", 710, 2599, "DEMO-TRK-012347"),
            12348: Order("delivered", 711, 3499, "DEMO-TRK-012348", "pending"),
            12349: Order("processing", 710, 2599),
        }
        self.products = {710: ("Cedar Desk Lamp", 2599, 8), 711: ("Slate Bottle", 3499, 0)}
        self.tickets = {}
        self.refund_reasons = {}

    def track_order(self, order_id):
        order = self.orders[order_id]
        return ToolSuccess(data={"order_id": order_id, "status": order.status,
                                 "tracking_number": order.tracking_number})

    def get_order_details(self, order_id):
        order = self.orders[order_id]
        return ToolSuccess(data={"order_id": order_id, "product_id": order.product_id,
                                 "total_cents": order.total_cents, "currency": "USD"})

    def cancel_order(self, order_id):
        order = self.orders[order_id]
        if order.status != "processing":
            return ToolFailure(error="order_not_cancellable")
        order.status = "cancelled"
        return ToolSuccess(data={"order_id": order_id, "status": order.status})

    def check_refund(self, order_id):
        return ToolSuccess(data={"order_id": order_id, "refund_status": self.orders[order_id].refund_status})

    def request_refund(self, order_id, reason):
        order = self.orders[order_id]
        if order.refund_status != "not_requested":
            return ToolFailure(error="refund_already_requested")
        if order.status != "delivered":
            return ToolFailure(error="refund_not_eligible")
        order.refund_status = "pending"
        self.refund_reasons[order_id] = reason
        return self.check_refund(order_id)

    def get_product_info(self, product_id):
        if product_id not in self.products:
            return ToolFailure(error="product_not_found")
        name, price_cents, _ = self.products[product_id]
        return ToolSuccess(data={"product_id": product_id, "name": name,
                                 "price_cents": price_cents, "currency": "USD"})

    def check_product_availability(self, product_id):
        if product_id not in self.products:
            return ToolFailure(error="product_not_found")
        _, _, quantity = self.products[product_id]
        return ToolSuccess(data={"product_id": product_id, "in_stock": quantity > 0, "quantity": quantity})

    def get_shipping_information(self, order_id):
        tracking_number = self.orders[order_id].tracking_number
        if tracking_number is None:
            return ToolFailure(error="shipping_pending")
        return ToolSuccess(data={"order_id": order_id, "carrier": "Demo Parcel",
                                 "service": "standard", "tracking_number": tracking_number})

    def create_support_ticket(self, subject, description):
        ticket_id = f"DEMO-T-{len(self.tickets) + 1:03d}"
        self.tickets[ticket_id] = {"subject": subject, "description": description}
        return ToolSuccess(data={"ticket_id": ticket_id, "status": "open"})


@dataclass(frozen=True)
class Tool:
    handler: Callable[..., ToolSuccess | ToolFailure]
    description: str
    params: type[StrictModel]
    sensitivity: Literal["publique", "privée", "écriture"]
    conditions: str
    result_fields: str
    errors: tuple[str, ...] = ()

    @property
    def schema(self):
        return self.params.model_json_schema()


TOOLS = {
    tool.handler.__name__: tool for tool in (
        Tool(Store.track_order, "Track an order's current delivery status.", OrderArgs, "privée",
             "Commande accessible à la session", "order_id, status, tracking_number"),
        Tool(Store.get_order_details, "Look up the items or total on an order.", OrderArgs, "privée",
             "Commande accessible à la session", "order_id, product_id, total_cents, currency"),
        Tool(Store.cancel_order, "Cancel an order at the customer's request.", OrderArgs, "écriture",
             "Commande accessible et en préparation, avec confirmation", "order_id, status",
             ("order_not_cancellable",)),
        Tool(Store.check_refund, "Look up the status of an existing refund.", OrderArgs, "privée",
             "Commande accessible à la session", "order_id, refund_status"),
        Tool(Store.request_refund, "Start a new refund request for an order.", RefundArgs, "écriture",
             "Commande accessible et livrée, remboursement inédit, avec confirmation",
             "order_id, refund_status", ("refund_not_eligible", "refund_already_requested")),
        Tool(Store.get_product_info, "Look up a product's name or price.", ProductArgs, "publique",
             "Produit du catalogue fictif", "product_id, name, price_cents, currency", ("product_not_found",)),
        Tool(Store.check_product_availability, "Check whether a product is in stock.", ProductArgs, "publique",
             "Produit du catalogue fictif", "product_id, in_stock, quantity", ("product_not_found",)),
        Tool(Store.get_shipping_information, "Look up the carrier, shipping service or tracking number.",
             OrderArgs, "privée", "Commande accessible avec expédition enregistrée",
             "order_id, carrier, service, tracking_number", ("shipping_pending",)),
        Tool(Store.create_support_ticket, "Open a support ticket with a subject and description.", TicketArgs,
             "écriture", "Sujet et description renseignés, avec confirmation", "ticket_id, status"),
    )
}
