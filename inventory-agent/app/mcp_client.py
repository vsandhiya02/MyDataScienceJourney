import json
import sys

from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters


# Absolute path to our MCP server
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MCP_SERVER_PATH = (
    PROJECT_ROOT
    / "mcp_server"
    / "server.py"
)


def get_server_parameters():
    """
    Configure the MCP server subprocess.
    """

    return StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_PATH)],
        cwd=str(PROJECT_ROOT),
    )


def parse_mcp_result(result: Any) -> dict:
    """
    Convert MCP tool output into a Python dictionary.
    """

    if result.is_error:
        raise RuntimeError(
            f"MCP tool failed: {result.content}"
        )

    # Structured response
    if result.structured_content is not None:

        data = result.structured_content

        if (
            isinstance(data, dict)
            and set(data.keys()) == {"result"}
        ):
            return data["result"]

        return data

    # JSON text response
    for item in result.content:

        if item.type == "text":
            return json.loads(item.text)

    raise ValueError(
        "MCP tool returned no usable JSON result."
    )


async def get_stock_from_mcp(
    product_name: str,
) -> dict:

    server_params = get_server_parameters()

    async with Client(server_params) as client:

        result = await client.call_tool(
            "get_product_stock",
            {
                "product_name": product_name,
            },
        )

        return parse_mcp_result(result)


async def get_low_stock_from_mcp(
    threshold: int = 5,
) -> dict:

    server_params = get_server_parameters()

    async with Client(server_params) as client:

        result = await client.call_tool(
            "list_low_stock_products",
            {
                "threshold": threshold,
            },
        )

        return parse_mcp_result(result)


async def calculate_value_from_mcp(
    quantity: int,
    price: float,
) -> dict:

    server_params = get_server_parameters()

    async with Client(server_params) as client:

        result = await client.call_tool(
            "calculate_inventory_value",
            {
                "quantity": quantity,
                "price": price,
            },
        )

        return parse_mcp_result(result)