from typing import List
from core.models import Doc

def format_docs(docs: List[Doc]) -> str:
    xml_table = "<documents>\n"
    for doc in docs:
        summary = doc.get("summary", doc["content"][:100] + "...")
        xml_table += f'<doc>{summary}</doc>\n'
    xml_table += "</documents>"
    return xml_table

def format_taxonomy(clusters):
    xml = "<taxonomy>\n"
    for label in clusters:
        xml += "  <cluster>\n"
        xml += f'    <id>{label["id"]}</id>\n'
        xml += f'    <name>{label["name"]}</name>\n'
        xml += f'    <description>{label["description"]}</description>\n'
        xml += "  </cluster>\n"
    xml += "</taxonomy>"
    return xml