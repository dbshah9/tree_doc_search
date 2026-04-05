import re
from node import Node

CHUNK_SIZE    = 300   # words
CHUNK_OVERLAP = 50

def _make_id(doc_id: str, counter: list) -> str:
    counter[0] += 1
    return f"{doc_id}__{counter[0]}"

def _flush_chunk(buffer: list, parent: Node, node_map: dict, counter: list, doc_id: str):
    text = " ".join(buffer).strip()
    if not text:
        return
    nid  = _make_id(doc_id, counter)
    node = Node(id=nid, text=text, level=parent.level + 1, parent_id=parent.id)
    node_map[nid] = node
    parent.children.append(nid)
    buffer.clear()

def build_tree(doc_text: str, doc_id: str = "doc") -> dict:
    """
    Parse a document into a tree of Nodes.
    - Markdown headings (# ## ### ####) define hierarchy levels.
    - Body text under each heading becomes leaf chunk nodes.
    - Falls back to sliding-window chunks if no headings found.

    Returns: node_map  { node_id -> Node }
    """
    node_map: dict[str, Node] = {}
    root = Node(id=doc_id, text="", level=0)
    node_map[doc_id] = root
    counter = [0]

    heading_re = re.compile(r"^(#{1,4})\s+(.+)")
    lines      = doc_text.splitlines()
    has_headings = any(heading_re.match(l) for l in lines)

    # ── fallback: no headings → flat sliding window ──────────
    if not has_headings:
        words = doc_text.split()
        i = 0
        while i < len(words):
            chunk_words = words[i : i + CHUNK_SIZE]
            text  = " ".join(chunk_words)
            nid   = _make_id(doc_id, counter)
            node  = Node(id=nid, text=text, level=1, parent_id=doc_id)
            node_map[nid] = node
            root.children.append(nid)
            i += CHUNK_SIZE - CHUNK_OVERLAP
            if i + CHUNK_SIZE > len(words) and i < len(words):
                # final partial chunk
                text  = " ".join(words[i:])
                nid   = _make_id(doc_id, counter)
                node  = Node(id=nid, text=text, level=1, parent_id=doc_id)
                node_map[nid] = node
                root.children.append(nid)
                break
        return node_map

    # ── heading-aware parse ───────────────────────────────────
    active_parent            = root
    current_parent_by_level  = {0: root}
    buffer: list[str]        = []

    for line in lines:
        match = heading_re.match(line)
        if match:
            _flush_chunk(buffer, active_parent, node_map, counter, doc_id)

            depth = len(match.group(1))   # 1–4
            title = match.group(2).strip()
            nid   = _make_id(doc_id, counter)
            node  = Node(id=nid, text=title, level=depth)

            # find nearest shallower ancestor
            parent_level = depth - 1
            while parent_level >= 0 and parent_level not in current_parent_by_level:
                parent_level -= 1
            parent = current_parent_by_level.get(parent_level, root)

            node.parent_id = parent.id
            parent.children.append(nid)
            node_map[nid] = node

            current_parent_by_level[depth] = node
            # invalidate deeper cached levels
            for lvl in list(current_parent_by_level):
                if lvl > depth:
                    del current_parent_by_level[lvl]

            active_parent = node
        else:
            if line.strip():
                buffer.append(line.strip())

    _flush_chunk(buffer, active_parent, node_map, counter, doc_id)
    return node_map


def collect_leaves(node_map: dict) -> list[Node]:
    """Nodes with no children and non-empty text."""
    return [n for n in node_map.values() if not n.children and n.text.strip()]