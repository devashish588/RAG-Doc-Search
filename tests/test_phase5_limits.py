import pytest
from pydantic import ValidationError
from backend.api_v1 import AskRequest
from backend.schemas import SearchRequest

def test_advertised_v1_limits_survive_the_internal_search_boundary():
    public=AskRequest(question='q'*2000,top_k_dense=50,top_k_sparse=50,top_k_fused=50)
    internal=SearchRequest(query=public.question,top_k=public.top_k_fused)
    assert len(internal.query)==2000 and internal.top_k==50

@pytest.mark.parametrize('question,k',[('q'*2001,5),('valid',51)])
def test_both_boundaries_reject_values_outside_the_contract(question,k):
    with pytest.raises(ValidationError):AskRequest(question=question,top_k_dense=k)
    with pytest.raises(ValidationError):SearchRequest(query=question,top_k=k)
