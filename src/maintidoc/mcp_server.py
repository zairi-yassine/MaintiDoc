"""Je sers l'historique et les tickets via MCP, comme dans le cours.

Les données sont simulées et étiquetées comme telles, comme demandé par
le cahier des charges. L'appel client-serveur et le contrôle
d'approbation, eux, sont réels.
"""

from mcp.server import MCPServer

from maintidoc.approval import valid_approval_token

mcp = MCPServer("MaintiDocMCP")

# Je simule le service de maintenance ; je ne prétends pas que ces données sont réelles.
HISTORY = {
    "SAN-LAB-2000": [
        {"date": "2026-11-18", "event": "Contrôle des disques", "result": "Aucun disque en échec"},
        {"date": "2026-12-02", "event": "Alerte capacité", "result": "Capacité libre faible signalée"},
    ]
}
OPEN_TICKETS = {
    "SAN-LAB-2000": [
        {"id": "TCK-1042", "title": "Vérifier la capacité libre", "status": "open"}
    ]
}
CREATED_TICKETS = {}


@mcp.tool()
def get_equipment_history(equipment_id: str) -> dict:
    """Retourne l'historique de maintenance simulé d'un équipement."""
    return {
        "equipment_id": equipment_id,
        "simulated": True,
        "history": HISTORY.get(equipment_id, []),
    }


@mcp.tool()
def get_open_tickets(equipment_id: str) -> dict:
    """Retourne les tickets ouverts simulés d'un équipement."""
    return {
        "equipment_id": equipment_id,
        "simulated": True,
        "tickets": OPEN_TICKETS.get(equipment_id, []),
    }


@mcp.tool()
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> dict:
    """Crée un ticket simulé seulement si l'approbation correspond au contenu exact."""
    if not valid_approval_token(equipment_id, title, description, approval_token):
        return {"created": False, "error": "Approbation absente ou contenu modifié après approbation."}

    # Je rends la création idempotente : le même contenu approuvé ne crée pas deux tickets.
    key = approval_token
    if key not in CREATED_TICKETS:
        CREATED_TICKETS[key] = {
            "id": f"TCK-{1043 + len(CREATED_TICKETS)}",
            "equipment_id": equipment_id,
            "title": title,
            "description": description,
            "status": "open",
            "simulated": True,
        }
    return {"created": True, "ticket": CREATED_TICKETS[key]}


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="127.0.0.1", port=2222)
