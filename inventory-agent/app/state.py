from typing import Any, TypedDict


class AgentState(TypedDict, total=False):

    user_message: str
    normalized_message: str

    route: str
    product_name: str

    # Conversation memory
    last_route: str

    # MCP results
    stock_result: Any
    calculation_result: Any
    tool_result: Any

    # Human approval
    approved: bool

    response: str