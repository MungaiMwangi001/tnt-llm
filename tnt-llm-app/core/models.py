from typing import List, Dict, Optional, TypedDict
from typing import Annotated
import operator

class Doc(TypedDict):
    id: str
    content: str
    summary: Optional[str]
    explanation: Optional[str]
    category: Optional[str]
    cluster_id: Optional[str]

class TaxonomyGenerationState(TypedDict):
    documents: List[Doc]
    minibatches: List[List[int]]
    clusters: Annotated[List[List[dict]], operator.add]