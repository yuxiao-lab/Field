import torch
from field.models import ResidualWideDecoder
from field.training.decoder_math import chunk_groups
from field.training.decoder import initialize_decoder, decoder_body_hash


def test_pretrained_decoder_body_frozen(tmp_path):
    torch.manual_seed(71);source=ResidualWideDecoder(4,9,8,16,1)
    ck=tmp_path/'mouse.pt';torch.save(dict(model_state_dict=source.state_dict()),ck)
    model=ResidualWideDecoder(4,7,8,16,1);initialize_decoder(model,'mouse_pretrained',ck)
    frozen=decoder_body_hash(model)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    model(torch.randn(6,4))[0].square().mean().backward();optimizer.step()
    assert decoder_body_hash(model)==frozen
    assert all(p.requires_grad==name.startswith(('nonlinear_head.','linear_skip.')) for name,p in model.named_parameters())


def test_runtime_chunk_groups_use_every_cell_once():
    ranges=[dict(start=0,stop=7),dict(start=7,stop=19),dict(start=19,stop=23)]
    groups=list(chunk_groups(ranges,4,2,True,42))
    visited=[i for g in groups for start,stop,_ in g for i in range(start,stop)]
    assert sorted(visited)==list(range(23))
    assert groups==list(chunk_groups(ranges,4,2,True,42))
