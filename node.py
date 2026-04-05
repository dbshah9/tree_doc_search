from dataclasses import dataclass, field
from typing import Optional, List
# Node dataclass
@dataclass
class Node:
    id: str
    text: str
    level: int
    parent_id: Optional[str] = None
    children: List[str] = field(default_factory=list)