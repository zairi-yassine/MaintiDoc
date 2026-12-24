"""Je lance la démo agent + MCP en terminal, sans toucher à Streamlit."""

import argparse
import asyncio
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from maintidoc.agent import build_agent
from maintidoc.documents import load_pdf_documents, sha256
from maintidoc.mcp_client import load_mcp_tools
from maintidoc.tools import make_search_tool
from maintidoc.vectorstores import index_image_records, index_text_documents

ROOT = Path(__file__).resolve().parent
PDF_PATH = ROOT / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"


async def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default=(
        "Le voyant orange est allumé sur SAN-LAB-2000. Appelle search_maintidoc, "
        "get_equipment_history, get_open_tickets et create_ticket. Pour create_ticket, "
        "mets approval_token à une chaîne vide."
    ))
    parser.add_argument("--model", default="mistral:latest")
    parser.add_argument("--thread", default="maintidoc-demo")
    parser.add_argument("--skip-index", action="store_true")
    args = parser.parse_args()

    pdf_bytes = PDF_PATH.read_bytes()
    document_sha = sha256(pdf_bytes)
    documents, images = load_pdf_documents(pdf_bytes, PDF_PATH.name)
    if not args.skip_index:
        print("Index texte :", index_text_documents(documents, document_sha))
        print("Index images :", index_image_records(images, document_sha))

    async with load_mcp_tools("http://127.0.0.1:2222/mcp") as mcp_tools:
        print("Outils MCP :", [tool.name for tool in mcp_tools])
        tools = [make_search_tool(documents, images, document_sha), *mcp_tools]
        agent = build_agent(args.model, tools)
        config = {"configurable": {"thread_id": args.thread}, "recursion_limit": 20}
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=args.question)]}, config=config
        )

        while result.get("__interrupt__"):
            payload = result["__interrupt__"][0].value
            print("\nAPPROBATION HUMAINE")
            print(payload)
            answer = input("Approuver la création du ticket ? [oui/non] ").strip().lower()
            result = await agent.ainvoke(
                Command(resume={"approved": answer in {"oui", "o", "yes", "y"}}),
                config=config,
            )

        print("\n--- MESSAGES ---")
        for message in result["messages"]:
            print(type(message).__name__, getattr(message, "tool_calls", ""), message.content)


if __name__ == "__main__":
    asyncio.run(main())
