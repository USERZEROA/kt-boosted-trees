"""The network of CoKT, loaded at run time from a clone of the authors' repository.

github.com/githubg0/CoKT states no licence, so this folder contains none of its code. Get it with

    git clone https://github.com/githubg0/CoKT
    git -C CoKT checkout 15a7f3cc1a4050edfb257b1c92bea87c68c1df3c

and pass the folder to kt17_cokt.py or kt17_cokt_tune.py with --cokt. `build` checks the two files it reads, creates the
official class and supplies what the study replaces: the stored states of the peers and the loop over a sequence.

The official class creates four parameters as nn.Parameter(...).to(device). On a GPU the result is a plain tensor that no
optimiser ever sees. Here the class is created on the CPU and then moved, so all four are trained.
"""
import hashlib
import importlib
import pickle
import sys
import tempfile
import types
from pathlib import Path

import torch

SHA256 = {"models.py": "080b5a739109d5a4edc976952ed5727a7bcfc98f4e6d7a5680816e02fefa7583",
          "modules.py": "df4533f0a5297c74c1fc58c1d8f228dde6db4831fe84e87363a727e05f159ec6"}
LOCAL = ("models", "modules", "utils")                                   # module names of the official repository
UNUSED = {"elasticsearch": "Elasticsearch", "matplotlib.pyplot": "show"}   # imported there, not needed by the network


def official_class(clone):
    """Import models.CoKT from the clone and leave sys.path and sys.modules as they were."""
    clone = Path(clone).resolve()
    for name, digest in SHA256.items():
        text = (clone / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(text).hexdigest() != digest:
            raise ValueError(f"{name} differs from the version used in the study")
    names = LOCAL + tuple(UNUSED) + ("matplotlib",)
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, str(clone))
    try:
        sys.modules["matplotlib"] = types.ModuleType("matplotlib")
        for name, attribute in UNUSED.items():
            sys.modules[name] = types.ModuleType(name); setattr(sys.modules[name], attribute, None)
        return importlib.import_module("models").CoKT
    finally:
        sys.path.remove(str(clone))
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


def build(clone, n_questions, n_concepts, max_concepts, dim, heads, see_ref, dropout=0.0):
    """Question and concept codes start at 1; 0 is padding."""
    class Network(official_class(clone)):
        def attach(self, device, states, questions, concepts, responses):
            """Use the study's tables of the peer interactions; row 0 is the empty peer."""
            self.to(device); self.device = device
            self.zeros, self.ones = self.zeros.to(device), self.ones.to(device)
            self.states, self.problem_ids, self.concept_ids, self.response_ids = states, questions.unsqueeze(1), concepts, responses
            return self

        def step_state(self, h, question, concepts, response):
            """One recurrent step without peers, for the stored states."""
            v = self.obtain_prob_rep(question, concepts, 2); right = response.float().unsqueeze(-1)
            return self.gru_cell(torch.cat([v * right, v * (1 - right)], -1), h)

        def forward(self, questions, concepts, responses, peers):
            n, steps = questions.shape
            h = torch.zeros(n, dim, device=questions.device)
            past_h, past_r, past_v, logits = [h], [torch.zeros(n, device=h.device)], [torch.zeros(n, 2 * dim, device=h.device)], []
            for i in range(steps):
                x = (questions[:, i], concepts[:, i], None, responses[:, i], peers[:, i], None, None)
                h, logit, v = self.cell(h, x, torch.stack(past_h, 1), torch.stack(past_r, 1), torch.stack(past_v, 1))
                past_h.append(h); past_r.append(responses[:, i].float()); past_v.append(v); logits.append(logit)
            return torch.stack(logits, 1)

    with tempfile.TemporaryDirectory() as folder:
        with open(Path(folder) / "train_data_len.pkl", "wb") as f:       # the class reads the size of its own tables
            pickle.dump(1, f)
        return Network(types.SimpleNamespace(
            see_ref=see_ref, dim=dim, prob_dim=dim, concept_num=n_concepts + 1, problem_number=n_questions + 1,
            max_concepts=max_concepts, data_dir=folder + "/", device="cpu", heads=heads, n_layer=1, dropout=dropout,
            max_sample_num=see_ref, seq_len=0))
