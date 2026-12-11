"""Regression checks for the equations, projection, sampler and epoch-boundary resume."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import contextlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch_geometric.data import Batch, Data
from Configures import data_args, model_args, train_args
from experiment_recovery import read_checkpoint
from models import GnnNets
from models.prototype_math import prototype_costs, similarity, squared_distances
from models.protgnn_plus import ConditionalSubgraphSampler, train_sampler_epoch
from models.train_gnns import train_GC
from my_mcts import GraphSearch, mcts, project_prototypes
from Results.run_experiments import checkpoint_protocol_id, file_hash, protocol_id


class Fixture(list):
    num_node_features = 4
    num_classes = 2


def fixture():
    gen = torch.Generator().manual_seed(77)
    graphs = Fixture()
    for i in range(40):
        n = 3 + i % 5
        links = torch.stack((torch.arange(n - 1), torch.arange(1, n)))
        graphs.append(Data(x=torch.randn(n, 4, generator=gen), edge_index=torch.cat((links,links.flip(0)),1),
                           y=torch.tensor([i % 2])))
    return graphs


class PaperProtocol(unittest.TestCase):
    def setUp(self):
        for obj in (model_args, train_args, data_args):
            old = vars(obj).copy()
            self.addCleanup(vars(obj).update, old)
        self.device = torch.device(os.getenv("PROTGNN_TEST_DEVICE", "cpu"))
        model_args.device = self.device
        model_args.model_name = "gin"
        model_args.enable_prot = model_args.enable_prot_plus = True
        model_args.num_prototypes_per_class = 2
        data_args.seed = 7
        train_args.batch_size = 8
        train_args.sampling_epochs = 2
        train_args.proj_epochs = 1
        train_args.projection_period = 2
        train_args.max_epochs = 3
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        self.reset_seed()

    def reset_seed(self):
        np.random.seed(7)
        random.seed(7)
        torch.manual_seed(7)
        torch.cuda.manual_seed_all(7)

    def test_equations_and_initialization(self):
        d = torch.tensor([0.,1.,1e8,1e10],device=self.device,requires_grad=True)
        observed = similarity(d)
        reference = torch.log((d.double()+1)/(d.double()+1e-4))
        self.assertTrue(torch.allclose(observed.double(), reference, rtol=3e-6, atol=1e-15))
        self.assertGreater(observed[-1].item(), 0)
        observed.sum().backward()
        self.assertTrue(torch.all(d.grad < 0))
        x=torch.tensor([[10000.,10000.125]],device=self.device)
        self.assertEqual(squared_distances(x,x).item(),0)
        self.assertEqual(squared_distances(x,x+0.125).item(),0.03125)
        model=GnnNets(4,2,model_args).model
        self.assertTrue(torch.equal(model.last_layer.weight,model.prototype_class_identity.T))
        cluster, sep, div = prototype_costs(torch.tensor([[1.,3.,5.,7.],[4.,5.,2.,9.]]),
            torch.tensor([0,1]),torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,-1.]]),model.prototype_class_identity)
        self.assertAlmostEqual(float(cluster),1.5); self.assertAlmostEqual(float(sep),-4.5)
        self.assertAlmostEqual(float(div),1.4,places=5)

    def test_projection_and_sampler(self):
        graphs=fixture()
        model=GnnNets(4,2,model_args); model.to_device(); model.eval()
        proto=model.model.prototype_vectors[0].detach()
        nodes,reward,embedding=mcts(graphs[0],model,proto)
        expected=model(Batch.from_data_list([graphs[0]]))[3]
        self.assertEqual(nodes,list(range(3)))
        self.assertTrue(torch.allclose(embedding,expected))
        self.assertAlmostEqual(reward,float(similarity((expected-proto).square().sum()).detach()),places=5)
        g=GraphSearch(graphs[4]); reduced=g.induced((0,1,2))
        self.assertEqual(reduced.num_nodes,3); self.assertEqual(reduced.num_edges,4)
        subset=torch.utils.data.Subset(graphs,list(range(len(graphs))))
        projected=project_prototypes(subset,model)
        for row in projected:
            selected=graphs[row["graph_id"]]
            self.assertEqual(int(selected.y),row["class"])
            sub=GraphSearch(selected).induced(tuple(row["nodes"]))
            actual=model(Batch.from_data_list([sub]))[3][0]
            self.assertTrue(torch.allclose(actual,model.model.prototype_vectors[row["prototype"]],rtol=1e-4,atol=1e-5))
        sampler=ConditionalSubgraphSampler(128,128).to(self.device)
        before=[p.detach().clone() for p in sampler.parameters()]
        backbone=[p.detach().clone() for p in model.parameters()]
        opt=torch.optim.SGD(sampler.parameters(),lr=.005)
        train_sampler_epoch(model,sampler,opt,[Batch.from_data_list(graphs[:8])],10,.01,True)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,sampler.parameters())))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(backbone,model.parameters())))

    def test_restart_repeats_same_trajectory(self):
        graphs=fixture()
        def run(folder, state=None):
            train_args.save_dir=str(folder)
            with (folder/'train.log').open('a' if state else 'w',encoding='utf-8',buffering=1) as log:
                with contextlib.redirect_stdout(log):
                    return train_GC(.10,.05,recovery=state,run_id="fixture")
        with tempfile.TemporaryDirectory() as temp, patch('models.train_gnns.get_dataset',return_value=graphs):
            a,b=(Path(temp)/n for n in ("continuous","resumed")); a.mkdir(); b.mkdir()
            self.reset_seed()
            result=run(a)
            self.reset_seed()
            pause=b/'PAUSE_AFTER_EPOCH'; pause.touch()
            with self.assertRaises(SystemExit): run(b)
            pause.unlink()
            with self.assertRaises(ValueError): read_checkpoint(b,"different protocol")
            saved=read_checkpoint(b,"fixture")
            self.assertEqual(saved['epoch'],1)
            self.assertEqual(result,run(b,saved))
            self.assertEqual(result["best_epoch"],3)
            astate=read_checkpoint(a,"fixture"); bstate=read_checkpoint(b,"fixture")
            for key in ("net","sampler"):
                for name, value in astate[key].items():
                    self.assertTrue(torch.equal(value,bstate[key][name]),name)

    def test_exact_checkpoint_across_projection_update(self):
        previous = {"source_sha256": "original", "seed": 1, "batch_size": 24}
        current = {**previous, "source_sha256": "optimized"}
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            protocol = folder / "protocol.json"
            checkpoint = folder / "recovery.pth"
            protocol.write_text(json.dumps(previous))
            checkpoint.write_bytes(b"previous checkpoint")
            with self.assertRaises(RuntimeError):
                checkpoint_protocol_id(folder, current)
            record = {"previous_protocol": previous, "next_source_sha256": current["source_sha256"],
                      "checkpoint_sha256": file_hash(checkpoint)}
            (folder / "projection_continuation.json").write_text(json.dumps(record))
            self.assertEqual(checkpoint_protocol_id(folder, current), protocol_id(previous))
            with self.assertRaises(ValueError):
                checkpoint_protocol_id(folder, {**current, "batch_size": 48})
            checkpoint.write_bytes(b"different checkpoint")
            with self.assertRaises(RuntimeError):
                checkpoint_protocol_id(folder, current)
            checkpoint.write_bytes(b"previous checkpoint")
            protocol.write_text(json.dumps(current))
            self.assertEqual(checkpoint_protocol_id(folder, current), protocol_id(previous))
            checkpoint.write_bytes(b"next checkpoint")
            self.assertEqual(checkpoint_protocol_id(folder, current), protocol_id(current))
            checkpoint.unlink()
            with self.assertRaises(ValueError):
                checkpoint_protocol_id(folder, current)


if __name__ == "__main__":
    unittest.main(verbosity=2)
