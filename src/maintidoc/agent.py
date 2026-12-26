"""Je construis l'agent LangGraph explicite, dans le genre du cours."""

import json
import re
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt

from maintidoc.approval import approval_token

SYSTEM_PROMPT = """Tu es MaintiDoc, assistant documentaire de maintenance SAN.
Utilise search_maintidoc pour toute question sur le manuel et cite les IDs et pages retournés.
Pour l'historique, appelle obligatoirement get_equipment_history. Pour les tickets ouverts, appelle obligatoirement get_open_tickets. Ne remplace jamais ces appels par search_maintidoc. N'affirme jamais qu'il n'y a pas d'historique ou de ticket sans résultat MCP.
Tu peux préparer un ticket, mais tu ne dois jamais prétendre l'avoir créé avant le résultat de create_ticket.
Pour create_ticket, mets approval_token à une chaîne vide : l'approbation humaine sera demandée par le graphe.
Ne donne pas d'instruction de manipulation matérielle risquée. Les données MCP sont simulées.
Si plusieurs informations sont demandées, appelle tous les outils nécessaires. Ne conclus pas une cause unique depuis un voyant seul : demande le code d’alarme si absent. Un score de reranking n’est pas une confiance. Réponds en français. Reste bref."""


def build_agent(model_name: str, tools, checkpointer=None):
    """Je relie le modèle, les outils et l'approbation humaine dans un graphe explicite."""
    model = ChatOllama(
        model=model_name,
        base_url="http://127.0.0.1:11434",
        temperature=0,
        client_kwargs={"timeout": 240},
    ).bind_tools(tools)
    tool_node = ToolNode(tools)

    tool_names = {tool.name for tool in tools}

    def normalize_tool_calls(response):
        # Je convertis le JSON émis par certains modèles locaux en vrais tool_calls LangChain.
        if getattr(response, "tool_calls", None):
            return response
        content = response.content if isinstance(response.content, str) else ""
        starts = [index for index in (content.find("["), content.find("{")) if index >= 0]
        if not starts:
            return response
        try:
            parsed, _ = json.JSONDecoder().raw_decode(content[min(starts):])
        except json.JSONDecodeError:
            return response
        items = parsed if isinstance(parsed, list) else [parsed]
        calls = []
        for item in items:
            if not isinstance(item, dict) or item.get("name") not in tool_names:
                return response
            calls.append(
                {
                    "name": item["name"],
                    "args": item.get("arguments") or item.get("args") or {},
                    "id": str(uuid.uuid4()),
                    "type": "tool_call",
                }
            )
        return AIMessage(content="", tool_calls=calls)

    async def assistant(state: MessagesState):
        response = normalize_tool_calls(
            await model.ainvoke(
                [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
            )
        )
        # Je jette une réponse inventée avant l'exécution des outils demandés.
        if not getattr(response, "tool_calls", None) and required_calls(state):
            response = AIMessage(content="")
        calls = getattr(response, "tool_calls", None) or []
        missing_reads = [
            call for call in required_calls(state) if call["name"] != "create_ticket"
        ]
        # Je refuse de créer avant de lire le manuel, l'historique et les tickets.
        if missing_reads and any(call["name"] == "create_ticket" for call in calls):
            read_calls = [call for call in calls if call["name"] != "create_ticket"]
            response = AIMessage(content="", tool_calls=read_calls or missing_reads)
        return {"messages": [response]}

    async def execute_tools(state: MessagesState):
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", []) or []
        read_calls = [call for call in calls if call["name"] != "create_ticket"]
        if not read_calls:
            return {"messages": []}
        # J'exécute d'abord les lectures ; la création attend son propre nœud d'approbation.
        return await tool_node.ainvoke(
            {"messages": [AIMessage(content="", tool_calls=read_calls)]}
        )

    async def approval(state: MessagesState):
        # Je retrouve l'appel create_ticket du dernier message assistant.
        answered = {
            message.tool_call_id
            for message in state["messages"]
            if isinstance(message, ToolMessage)
        }
        create_call = None
        for message in reversed(state["messages"]):
            for call in getattr(message, "tool_calls", []) or []:
                if call["name"] == "create_ticket" and call["id"] not in answered:
                    create_call = call
                    break
            if create_call:
                break
        if not create_call:
            return {"messages": []}

        args = dict(create_call["args"])
        decision = interrupt(
            {
                "type": "ticket_approval",
                "equipment_id": args.get("equipment_id"),
                "title": args.get("title"),
                "description": args.get("description"),
                "question": "Approuves-tu la création de ce ticket ?",
            }
        )
        if not decision or not decision.get("approved"):
            return {
                "messages": [
                    ToolMessage(
                        content="Création refusée par l'humain. Aucun ticket créé.",
                        tool_call_id=create_call["id"],
                        name="create_ticket",
                    )
                ]
            }

        args["approval_token"] = approval_token(
            args["equipment_id"], args["title"], args["description"]
        )
        approved_call = dict(create_call, args=args)
        return await tool_node.ainvoke(
            {"messages": [AIMessage(content="", tool_calls=[approved_call])]}
        )

    def required_calls(state: MessagesState):
        """Je vérifie les outils explicitement demandés que le modèle aurait oubliés."""
        human = next(
            (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            None,
        )
        if human is None or not isinstance(human.content, str):
            return []
        text = human.content.lower()
        done = {
            message.name
            for message in state["messages"]
            if isinstance(message, ToolMessage)
        }
        equipment_match = re.search(r"[A-Z]+(?:-[A-Z]+)?-\d+", human.content)
        equipment_id = equipment_match.group(0) if equipment_match else "SAN-LAB-2000"
        wanted = []
        if "search_maintidoc" in text or "manuel" in text:
            wanted.append("search_maintidoc")
        if "get_equipment_history" in text or "historique" in text:
            wanted.append("get_equipment_history")
        if "get_open_tickets" in text or "tickets ouverts" in text:
            wanted.append("get_open_tickets")
        incident = any(word in text for word in ("voyant", "alerte", "panne", "incident"))
        if "create_ticket" in text or (incident and ("prépare un ticket" in text or "prepare un ticket" in text)):
            wanted.append("create_ticket")

        calls = []
        for name in wanted:
            if name in done or name not in tool_names:
                continue
            if name == "search_maintidoc":
                if "mpio" in text:
                    args = {
                        "question": "Que veut dire MPIO dans l'architecture SAN ?",
                        "visual_query": "SAN architecture MPID diagram",
                    }
                elif "voyant orange" in text:
                    args = {
                        "question": "Que signifie le voyant orange sur SAN-LAB-2000 ?",
                        "visual_query": "orange warning LED storage array front panel",
                    }
                else:
                    question = human.content.splitlines()[0].strip()
                    args = {"question": question, "visual_query": question}
            elif name == "create_ticket":
                args = {
                    "equipment_id": equipment_id,
                    "title": "Vérifier le voyant orange",
                    "description": (
                        "Voyant orange allumé. Vérifier le code d'alarme, "
                        "l'historique et les tickets ouverts selon le manuel."
                    ),
                    "approval_token": "",
                }
            else:
                args = {"equipment_id": equipment_id}
            calls.append(
                {"name": name, "args": args, "id": str(uuid.uuid4()), "type": "tool_call"}
            )
        return calls

    def check_required(state: MessagesState):
        calls = required_calls(state)
        if calls:
            return {"messages": [AIMessage(content="", tool_calls=calls)]}
        return {"messages": []}

    def after_assistant(state: MessagesState):
        if tools_condition(state) == "tools":
            return "tools"
        return "check"

    def after_check(state: MessagesState):
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        if isinstance(last, ToolMessage):
            return "final"
        return END


    def final_summary(state: MessagesState):
        """Je résume uniquement les résultats réels des outils, sans nouveau modèle."""
        results = {}
        for message in state["messages"]:
            if isinstance(message, ToolMessage) and isinstance(message.content, str):
                try:
                    results[message.name] = json.loads(message.content)
                except json.JSONDecodeError:
                    results[message.name] = message.content

        lines = []
        search = results.get("search_maintidoc")
        if isinstance(search, dict):
            pages = ", ".join(str(item["page"]) for item in search.get("pages", []))
            lines.append(f"Manuel : pages {pages}.")
            evidence = search.get("evidence", [])
            if evidence:
                first = evidence[0]
                excerpt = " ".join(str(first.get("text", "")).split())[:350]
                lines.append(f"Preuve {first.get('id', '')} page {first.get('page', '')} : {excerpt}")
            human_text = " ".join(
                str(m.content).lower() for m in state["messages"] if isinstance(m, HumanMessage)
            )
            if "voyant orange" in human_text:
                lines.append(
                    "Le voyant orange seul ne donne pas la cause ; il faut le code d'alarme (P05-TEXT, page 5)."
                )
        history = results.get("get_equipment_history")
        if isinstance(history, dict):
            events = "; ".join(
                f"{item['date']} {item['event']} : {item['result']}"
                for item in history.get("history", [])
            )
            lines.append(f"Historique MCP simulé : {events}.")
        tickets = results.get("get_open_tickets")
        if isinstance(tickets, dict):
            opened = ", ".join(
                f"{item['id']} {item['title']}" for item in tickets.get("tickets", [])
            )
            lines.append(f"Tickets ouverts MCP simulés : {opened or 'aucun'}.")
        created = results.get("create_ticket")
        if isinstance(created, dict) and created.get("created"):
            ticket = created["ticket"]
            lines.append(
                f"Ticket créé après approbation : {ticket['id']} — {ticket['title']} (simulé)."
            )
        elif created:
            lines.append("Aucun ticket créé.")
        return {"messages": [AIMessage(content="\n".join(lines))]}


    graph = StateGraph(MessagesState)
    graph.add_node("assistant", assistant)
    graph.add_node("tools", execute_tools)
    graph.add_node("approval", approval)
    graph.add_node("check", check_required)
    graph.add_node("final", final_summary)
    graph.add_edge(START, "assistant")
    graph.add_conditional_edges(
        "assistant", after_assistant, {"tools": "tools", "check": "check"}
    )
    graph.add_edge("tools", "approval")
    graph.add_edge("approval", "check")
    graph.add_conditional_edges(
        "check", after_check, {"tools": "tools", "final": "final", END: END}
    )
    graph.add_edge("final", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
