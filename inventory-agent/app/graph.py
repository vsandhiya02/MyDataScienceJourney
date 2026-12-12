from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from app.state import AgentState
from app.query_normalizer import normalize_query

from app.mcp_client import (
    get_stock_from_mcp,
    get_low_stock_from_mcp,
    calculate_value_from_mcp,
)


# ==========================================
# PRODUCT CONFIGURATION
# ==========================================

PRODUCT_NAMES = {
    "keyboard": "Keyboard",
    "wireless mouse": "Wireless Mouse",
    "mouse": "Wireless Mouse",
    "laptop": "Laptop",
    "office chair": "Office Chair",
    "chair": "Office Chair",
    "notebook": "Notebook",
}


# ==========================================
# NODE 1: QUERY NORMALIZATION
# ==========================================

def normalize_query_node(state: AgentState) -> dict:

    original_message = state["user_message"]

    normalized_message = normalize_query(
        original_message
    )

    print(f"Original query: {original_message}")
    print(f"Normalized query: {normalized_message}")

    return {
        "normalized_message": normalized_message
    }


# ==========================================
# NODE 2: UNDERSTAND REQUEST
# ==========================================

def understand_request(state: AgentState) -> dict:

    message = state["normalized_message"].lower()

    print(f"Understanding request: {message}")

    detected_product = ""

    for keyword, product_name in PRODUCT_NAMES.items():
        if keyword in message:
            detected_product = product_name
            break

    # Conversation memory: reuse the previous product
    # when the current query does not mention one.
    if not detected_product:
        detected_product = state.get("product_name", "")

    # Explicit calculator request
    if (
        "calculate" in message
        or "total value" in message
        or "inventory value" in message
    ):
        return {
            "route": "calculator",
            "product_name": detected_product,
            "stock_result": None,
            "calculation_result": None,
            "approved": False,
            "response": "",
        }

    # Low-stock request
    if (
        "low stock" in message
        or "low-stock" in message
    ):
        return {
            "route": "low_stock",
            "product_name": "",
            "response": "",
        }

    # Conversation memory:
    # "What about laptops?"
    if (
        detected_product
        and (
            "what about" in message
            or "how about" in message
        )
        and state.get("last_route") == "calculator"
    ):
        return {
            "route": "calculator",
            "product_name": detected_product,
            "stock_result": None,
            "calculation_result": None,
            "approved": False,
            "response": "",
        }

    # Individual product stock request
    if detected_product:
        return {
            "route": "product_stock",
            "product_name": detected_product,
            "response": "",
        }

    # General request
    return {
        "route": "general",
        "product_name": "",
        "response": "",
    }


# ==========================================
# ROUTER: MAIN ROUTING
# ==========================================

def route_request(state: AgentState) -> str:

    return state["route"]


# ==========================================
# NODE 3: PRODUCT STOCK HANDLER
# ==========================================

async def product_stock_handler(
    state: AgentState,
) -> dict:

    product_name = state["product_name"]

    print(f"Getting stock for: {product_name}")

    tool_result = await get_stock_from_mcp(
        product_name
    )

    if tool_result.get("found"):

        product = tool_result["product"]

        response = (
            f"{product['name']} has "
            f"{product['quantity']} units available. "
            f"The price is ₹{product['price']:.2f}."
        )

    else:

        response = tool_result.get(
            "message",
            "Product not found.",
        )

    return {
        "tool_result": tool_result,
        "response": response,
        "last_route": "product_stock",
    }


# ==========================================
# NODE 4: LOW-STOCK HANDLER
# ==========================================

async def low_stock_handler(
    state: AgentState,
) -> dict:

    print("Calling MCP low-stock tool")

    tool_result = await get_low_stock_from_mcp(
        threshold=5
    )

    products = tool_result.get("products", [])

    if not products:

        response = (
            "There are no products with stock "
            "of 5 units or less."
        )

    else:

        product_lines = [
            f"{product['name']}: "
            f"{product['quantity']} units"
            for product in products
        ]

        response = (
            "Low-stock products are:\n"
            + "\n".join(product_lines)
        )

    return {
        "tool_result": tool_result,
        "response": response,
        "last_route": "low_stock",
    }

# ==========================================
# NODE 5: RETRIEVE STOCK FOR CALCULATION
# ==========================================

async def retrieve_stock(
    state: AgentState,
) -> dict:

    product_name = state.get("product_name", "")

    if not product_name:

        return {
            "stock_result": {
                "found": False,
                "message": (
                    "Please specify a product. "
                    "For example: Calculate the total "
                    "value of keyboards."
                ),
            }
        }

    print(f"Retrieving stock for: {product_name}")

    stock_result = await get_stock_from_mcp(
        product_name
    )

    return {
        "stock_result": stock_result
    }


# ==========================================
# ROUTER: CHECK STOCK RESULT
# ==========================================

def check_stock_result(
    state: AgentState,
) -> str:

    stock_result = state.get("stock_result") or {}

    if stock_result.get("found"):
        return "approval"

    return "error"


# ==========================================
# NODE 6: HUMAN APPROVAL
# ==========================================

def human_approval(
    state: AgentState,
) -> dict:

    product = state["stock_result"]["product"]

    quantity = product["quantity"]
    price = product["price"]

    approval_request = {
        "action": "calculate_inventory_value",
        "product": product["name"],
        "quantity": quantity,
        "unit_price": price,
        "estimated_total": quantity * price,
        "message": (
            f"Approve calculating inventory value "
            f"for {product['name']}?"
        ),
    }

    print(
        "Waiting for human approval: "
        f"{product['name']}"
    )

    decision = interrupt(approval_request)

    return {
        "approved": decision is True
    }


# ==========================================
# ROUTER: APPROVAL DECISION
# ==========================================

def check_approval(
    state: AgentState,
) -> str:

    if state.get("approved"):
        return "approved"

    return "rejected"


# ==========================================
# NODE 7: CALCULATE VALUE
# ==========================================

async def calculate_value(
    state: AgentState,
) -> dict:

    stock_result = state["stock_result"]

    product = stock_result["product"]

    quantity = product["quantity"]
    price = product["price"]

    print(
        "Calculating inventory value: "
        f"{quantity} x {price}"
    )

    calculation_result = await calculate_value_from_mcp(
        quantity=quantity,
        price=price,
    )

    return {
        "calculation_result": calculation_result
    }


# ==========================================
# ROUTER: CHECK CALCULATION RESULT
# ==========================================

def check_calculation_result(
    state: AgentState,
) -> str:

    calculation_result = (
        state.get("calculation_result") or {}
    )

    if calculation_result.get("success"):
        return "success"

    return "error"


# ==========================================
# NODE 8: FORMAT FINAL RESPONSE
# ==========================================

def format_response(
    state: AgentState,
) -> dict:

    stock_result = state["stock_result"]
    calculation_result = state["calculation_result"]

    product = stock_result["product"]

    quantity = product["quantity"]
    price = product["price"]

    total_value = calculation_result["total_value"]

    response = (
        f"{product['name']} has {quantity} units available "
        f"at ₹{price:.2f} per unit. "
        f"The total inventory value is "
        f"₹{total_value:.2f}."
    )

    return {
        "tool_result": {
            "stock": stock_result,
            "calculation": calculation_result,
        },
        "response": response,
        "last_route": "calculator",
    }


# ==========================================
# NODE 9: REJECTION HANDLER
# ==========================================

def rejection_handler(
    state: AgentState,
) -> dict:

    return {
        "response": (
            "Inventory calculation was not approved. "
            "No calculation was performed."
        ),
        "last_route": "calculator",
    }


# ==========================================
# NODE 10: ERROR HANDLER
# ==========================================

def error_handler(
    state: AgentState,
) -> dict:

    stock_result = state.get("stock_result") or {}

    calculation_result = (
        state.get("calculation_result") or {}
    )

    if (
        calculation_result
        and not calculation_result.get("success")
    ):

        response = calculation_result.get(
            "message",
            "Inventory calculation failed.",
        )

    else:

        response = stock_result.get(
            "message",
            "Product information could not be retrieved.",
        )

    return {
        "tool_result": {
            "stock": stock_result,
            "calculation": calculation_result,
        },
        "response": response,
    }


# ==========================================
# NODE 11: GENERAL HANDLER
# ==========================================

def general_handler(
    state: AgentState,
) -> dict:

    return {
        "response": (
            "I can check product stock, list low-stock "
            "products, and calculate inventory value. "
            "For example: Calculate the total value "
            "of keyboards."
        )
    }

# ==========================================
# BUILD LANGGRAPH WORKFLOW
# ==========================================

builder = StateGraph(AgentState)


# ==========================================
# REGISTER NODES
# ==========================================

builder.add_node(
    "normalize_query",
    normalize_query_node,
)

builder.add_node(
    "understand_request",
    understand_request,
)

builder.add_node(
    "product_stock_handler",
    product_stock_handler,
)

builder.add_node(
    "low_stock_handler",
    low_stock_handler,
)

builder.add_node(
    "retrieve_stock",
    retrieve_stock,
)

builder.add_node(
    "human_approval",
    human_approval,
)

builder.add_node(
    "calculate_value",
    calculate_value,
)

builder.add_node(
    "format_response",
    format_response,
)

builder.add_node(
    "rejection_handler",
    rejection_handler,
)

builder.add_node(
    "error_handler",
    error_handler,
)

builder.add_node(
    "general_handler",
    general_handler,
)


# ==========================================
# START AND NORMALIZATION EDGES
# ==========================================

builder.add_edge(
    START,
    "normalize_query",
)

builder.add_edge(
    "normalize_query",
    "understand_request",
)


# ==========================================
# MAIN CONDITIONAL ROUTING
# ==========================================

builder.add_conditional_edges(
    "understand_request",
    route_request,
    {
        "product_stock": "product_stock_handler",
        "low_stock": "low_stock_handler",
        "calculator": "retrieve_stock",
        "general": "general_handler",
    },
)


# ==========================================
# STOCK VALIDATION ROUTING
# ==========================================

builder.add_conditional_edges(
    "retrieve_stock",
    check_stock_result,
    {
        "approval": "human_approval",
        "error": "error_handler",
    },
)


# ==========================================
# HUMAN APPROVAL ROUTING
# ==========================================

builder.add_conditional_edges(
    "human_approval",
    check_approval,
    {
        "approved": "calculate_value",
        "rejected": "rejection_handler",
    },
)


# ==========================================
# CALCULATION VALIDATION ROUTING
# ==========================================

builder.add_conditional_edges(
    "calculate_value",
    check_calculation_result,
    {
        "success": "format_response",
        "error": "error_handler",
    },
)


# ==========================================
# END EDGES
# ==========================================

builder.add_edge(
    "product_stock_handler",
    END,
)

builder.add_edge(
    "low_stock_handler",
    END,
)

builder.add_edge(
    "format_response",
    END,
)

builder.add_edge(
    "rejection_handler",
    END,
)

builder.add_edge(
    "error_handler",
    END,
)

builder.add_edge(
    "general_handler",
    END,
)


# ==========================================
# CONVERSATION MEMORY
# ==========================================

checkpointer = InMemorySaver()


# ==========================================
# COMPILE GRAPH
# ==========================================

graph = builder.compile(
    checkpointer=checkpointer
)