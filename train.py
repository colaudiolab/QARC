"""Training entry point for QARC (Split AVQA).

Run ``python train.py`` from the repository root after preparing the data and
features. The original training and evaluation protocol is retained.
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")
from dataset import IncrementalDataset, ReplayDataset, PROJECT_ROOT, DATA_DIR
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm
from tqdm.contrib import tzip
import qarc
from qarc import QARC

# Full-model .pkl files from the original implementation reference this module.
sys.modules.setdefault("audio_visual_model_incremental", qarc)

SAVE_DIR = PROJECT_ROOT / "save"
import torch
import torch.nn as nn
from torch.nn import functional as F
import matplotlib.pyplot as plt
plt.switch_backend('agg')
import numpy as np
from datetime import datetime
import random
from itertools import cycle

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True

def CE_loss(step_out_ans_num, logits, label):
    """Cross-entropy over the currently seen answer space.

    The original one-hot implementation is equivalent when labels are valid,
    but this version is safer when logits are larger than the active answer
    space or labels accidentally become float tensors.
    """
    label = label.long()
    logits = logits[:, :step_out_ans_num]
    if label.numel() > 0:
        min_y = int(label.min().detach().cpu().item())
        max_y = int(label.max().detach().cpu().item())
        if min_y < 0 or max_y >= step_out_ans_num:
            raise ValueError(
                f"CE target out of range: min={min_y}, max={max_y}, "
                f"num_classes={step_out_ans_num}, logits_shape={tuple(logits.shape)}"
            )
    return F.cross_entropy(logits, label)

def reasoning_compact_loss(reasoning_experts, reasoning_gates, labels, proto_bank, count_bank):
    reasoning_experts = F.normalize(reasoning_experts, dim=-1)
    gt_proto = proto_bank.detach()[labels]   # [B, 4, 512]
    gt_count = count_bank.detach()[labels]   # [B, 4]

    valid_mask = (gt_count > 0).float()
    weight = reasoning_gates.detach() * valid_mask

    if weight.sum().item() <= 1e-6:
        return reasoning_experts.new_tensor(0.0)

    dist = ((reasoning_experts - gt_proto) ** 2).sum(dim=-1)  # [B, 4]
    return (weight * dist).sum() / weight.sum().clamp(min=1e-6)

def top_1_acc(logits, target):
    top1_res = logits.argmax(dim=1)
    top1_acc = torch.eq(target, top1_res).sum().float() / len(target)
    return top1_acc.item()

def _forward_test_batch(model, test_samples, modality, device):
    """
    统一处理不同 modality 的测试前向，返回:
        probs  : [B, C]
        ans    : [B]
    """
    if modality == 'visual':
        test_visual, test_ans, test_id, test_labels = test_samples
        test_visual = test_visual.to(device)
        test_out_logits = model(visual=test_visual)

    elif modality == 'audio':
        test_audio, test_ans, test_id, test_labels = test_samples
        test_audio = test_audio.to(device)
        test_out_logits = model(audio=test_audio)

    else:
        test_audio, test_visual, test_ques, test_ans, test_id, test_labels = test_samples
        test_visual = test_visual.to(device)
        test_audio = test_audio.to(device)
        test_ques = test_ques.to(device)
        test_out_logits = model(audio=test_audio, visual=test_visual, question=test_ques)

    if isinstance(test_out_logits, (tuple, list)):
        test_out_logits = test_out_logits[0]

    test_out_logits = F.softmax(test_out_logits, dim=-1).detach().cpu()
    return test_out_logits, test_ans.cpu()


def adjust_learning_rate(args, optimizer, epoch):
    miles_list = np.array(args.milestones) - 1
    if epoch in miles_list:
        current_lr = optimizer.param_groups[0]['lr']
        new_lr = current_lr * 0.1
        print('Reduce lr from {} to {}'.format(current_lr, new_lr))
        for param_group in optimizer.param_groups: 
            param_group['lr'] = new_lr

def build_optimizer(args, model):
    shared_params = []
    fast_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        if ('_adapter.' in name) or ('classifier' in name) or ('answer_prior_head' in name):
            fast_params.append(p)
        else:
            shared_params.append(p)

    if len(fast_params) == 0:
        return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    param_groups = []
    if len(shared_params) > 0:
        param_groups.append({
            'params': shared_params,
            'lr': args.lr_shared
        })
    param_groups.append({
        'params': fast_params,
        'lr': args.lr
    })

    return torch.optim.Adam(param_groups, weight_decay=args.weight_decay)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    v = str(v).lower()
    if v in ('yes', 'true', 't', '1', 'y'):
        return True
    if v in ('no', 'false', 'f', '0', 'n'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def _safe_torch_load(path, map_location=None):
    try:
        obj = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location=map_location)
    # Older full-model checkpoints retain modules that no longer take part in forward.
    model = obj.module if isinstance(obj, nn.DataParallel) else obj
    if isinstance(model, QARC) and model.modality == 'audio-visual':
        if model.qber.active_tcm_steps != 1 or getattr(model.args, 'use_tcm', False):
            raise ValueError('Checkpoint used stage-specific TCM; load it with the original code.')
        for name in ('dropout', 'avgpool', 'fc_gl', 'fc1', 'fc2', 'fc3', 'fc4',
                     'relu1', 'relu2', 'relu3', 'relu4', 'temporal_conv'):
            if hasattr(model, name):
                delattr(model, name)
        if hasattr(model.qber, 'template_router'):
            delattr(model.qber, 'template_router')
        if hasattr(model.qber, 'tcm_tau'):
            delattr(model.qber, 'tcm_tau')
    return obj


def _checkpoint_path(args, task, step):
    return SAVE_DIR / args.dataset / args.modality / f"task_{task}_step_{step}_best_{args.modality}_model.pkl"


def _tc_proto_path(args, task, step):
    return SAVE_DIR / args.dataset / args.modality / f"task_{task}_step_{step}_tcp_prototypes.pt"


def _freeze_model(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad = False


def _sanitize_question_for_old_model(question, old_model):
    """Map tokens outside the old model vocabulary to <unk>=1."""
    if question is None or not hasattr(old_model, 'question_encoder'):
        return question
    vocab_size = old_model.question_encoder.word2vec.num_embeddings
    if question.numel() == 0 or int(question.max().detach().cpu().item()) < vocab_size:
        return question
    unk = torch.ones_like(question)
    return torch.where(question < vocab_size, question, unk)


def _forward_av_details(model, audio, visual, ques):
    """Return the QBER/QCAS/ARC outputs needed by CE, HD and TCP losses."""
    out = model(
        audio=audio,
        visual=visual,
        question=ques,
        out_logits=True,
        out_features=True,
        out_reasoning_features=True,
        out_feature_before_fusion=True,
        que_feature=True,
    )
    # Order from QARC.forward:
    # logits, fused, reasoning_experts, reasoning_gates,
    # audio_event, visual_event, question_feature
    return {
        'logits': out[0],
        'fused': out[1],
        'reasoning_experts': out[2],
        'reasoning_gates': out[3],
        'audio_event': out[4],
        'visual_event': out[5],
        'question': out[6],
    }


def _cosine_distill_loss(new_feat, old_feat, mask=None):
    if new_feat is None or old_feat is None:
        return None
    if mask is not None:
        new_feat = new_feat[mask]
        old_feat = old_feat[mask]
    if new_feat.numel() == 0:
        return None
    new_feat = F.normalize(new_feat, dim=-1)
    old_feat = F.normalize(old_feat.detach(), dim=-1)
    return 1.0 - torch.sum(new_feat * old_feat, dim=-1).mean()


def _logit_kd_loss(new_logits, old_logits, old_classes, temperature=2.0, mask=None):
    c = min(int(old_classes), int(new_logits.size(1)), int(old_logits.size(1)))
    if c <= 1:
        return new_logits.new_tensor(0.0)
    if mask is not None:
        new_logits = new_logits[mask]
        old_logits = old_logits[mask]
    if new_logits.numel() == 0:
        return new_logits.new_tensor(0.0)
    t = temperature
    log_p = F.log_softmax(new_logits[:, :c] / t, dim=1)
    q = F.softmax(old_logits[:, :c].detach() / t, dim=1)
    return F.kl_div(log_p, q, reduction='batchmean') * (t ** 2)


def historical_distillation_loss(new_out, old_out, old_classes, mask, args):

    loss = new_out['logits'].new_tensor(0.0)
    log = {}

    if getattr(args, 'hd_logit_weight', 0.0) > 0:
        loss_logit = _logit_kd_loss(
            new_out['logits'], old_out['logits'], old_classes,
            temperature=args.hd_kd_temp, mask=mask
        )
        loss = loss + args.hd_logit_weight * loss_logit
        log['hd_logit'] = float(loss_logit.detach().cpu().item())

    if getattr(args, 'hd_fused_weight', 0.0) > 0:
        loss_fused = _cosine_distill_loss(new_out['fused'], old_out['fused'], mask=mask)
        if loss_fused is not None:
            loss = loss + args.hd_fused_weight * loss_fused
            log['hd_fused'] = float(loss_fused.detach().cpu().item())

    if getattr(args, 'hd_event_weight', 0.0) > 0:
        loss_audio = _cosine_distill_loss(new_out['audio_event'], old_out['audio_event'], mask=mask)
        loss_visual = _cosine_distill_loss(new_out['visual_event'], old_out['visual_event'], mask=mask)
        event_terms = [x for x in [loss_audio, loss_visual] if x is not None]
        if len(event_terms) > 0:
            loss_event = torch.stack(event_terms).mean()
            loss = loss + args.hd_event_weight * loss_event
            log['hd_event'] = float(loss_event.detach().cpu().item())

    return loss, log


def _infer_num_concepts(label_to_ix):
    vals = []
    for v in label_to_ix.values():
        try:
            vals.append(int(v))
        except Exception:
            pass
    return max(vals) + 1 if len(vals) > 0 else 1


def build_label_to_task_tensor(args, dataset):
    """Map semantic label ids to outer linguistic task ids using prefixed labels."""
    label_to_ix = dataset.label_to_ix
    task_names = getattr(dataset, 'all_task', None)
    if task_names is None:
        task_names = ['Come_From', 'Happening', 'Where', 'Which']
    n = _infer_num_concepts(label_to_ix)
    mapping = torch.full((n,), -1, dtype=torch.long)
    for name, idx in label_to_ix.items():
        try:
            idx = int(idx)
        except Exception:
            continue
        for tid, task_name in enumerate(task_names):
            if str(name).startswith(task_name + '_'):
                mapping[idx] = tid
                break
    return mapping


def semantic_label_to_task(args, semantic_labels, label_to_task):
    target_device = semantic_labels.device
    sem = semantic_labels.detach().long().cpu()
    mapping = label_to_task.detach().long().cpu()
    fallback = (sem // max(1, int(getattr(args, 'all_class_num', 120)))).clamp(
        0, int(getattr(args, 'total_incremental_tasks', 4)) - 1
    )
    out = fallback.clone()
    valid = (sem >= 0) & (sem < mapping.numel())
    if valid.any():
        mapped = mapping[sem[valid]]
        use_mapped = mapped >= 0
        tmp = out[valid].clone()
        tmp[use_mapped] = mapped[use_mapped]
        out[valid] = tmp
    return out.to(target_device)


class TaskConceptPrototypeBank:
    """Outer-task and audio-visual concept prototype alignment bank (TCP)."""

    def __init__(self, embed_dim, num_tasks, num_concepts, momentum=0.9):
        self.embed_dim = int(embed_dim)
        self.num_tasks = int(num_tasks)
        self.num_concepts = int(num_concepts)
        self.momentum = float(momentum)
        self.task_proto = torch.zeros(self.num_tasks, self.embed_dim, device=device)
        self.task_count = torch.zeros(self.num_tasks, device=device)
        self.concept_proto = torch.zeros(self.num_concepts, self.embed_dim, device=device)
        self.concept_count = torch.zeros(self.num_concepts, device=device)

    def to(self, target_device):
        self.task_proto = self.task_proto.to(target_device)
        self.task_count = self.task_count.to(target_device)
        self.concept_proto = self.concept_proto.to(target_device)
        self.concept_count = self.concept_count.to(target_device)
        return self

    def state_dict(self):
        return {
            'embed_dim': self.embed_dim,
            'num_tasks': self.num_tasks,
            'num_concepts': self.num_concepts,
            'momentum': self.momentum,
            'task_proto': self.task_proto.detach().cpu(),
            'task_count': self.task_count.detach().cpu(),
            'concept_proto': self.concept_proto.detach().cpu(),
            'concept_count': self.concept_count.detach().cpu(),
        }

    def load_state_dict(self, state):
        task_proto = state['task_proto'].to(device)
        task_count = state['task_count'].to(device)
        concept_proto = state['concept_proto'].to(device)
        concept_count = state['concept_count'].to(device)
        nt = min(self.task_proto.size(0), task_proto.size(0))
        nc = min(self.concept_proto.size(0), concept_proto.size(0))
        self.task_proto[:nt] = task_proto[:nt]
        self.task_count[:nt] = task_count[:nt]
        self.concept_proto[:nc] = concept_proto[:nc]
        self.concept_count[:nc] = concept_count[:nc]

    @torch.no_grad()
    def update(self, q_feat, task_targets, concept_feat, concept_targets):
        q_norm = F.normalize(q_feat.detach(), dim=-1)
        for t in torch.unique(task_targets.detach()):
            tid = int(t.item())
            if tid < 0 or tid >= self.num_tasks:
                continue
            mask = task_targets == tid
            mean = F.normalize(q_norm[mask].mean(dim=0), dim=0)
            if self.task_count[tid] <= 0:
                self.task_proto[tid] = mean
            else:
                self.task_proto[tid] = F.normalize(
                    self.momentum * self.task_proto[tid] + (1.0 - self.momentum) * mean,
                    dim=0
                )
            self.task_count[tid] += int(mask.sum().item())

        c_norm = F.normalize(concept_feat.detach(), dim=-1)
        for c in torch.unique(concept_targets.detach()):
            cid = int(c.item())
            if cid < 0 or cid >= self.num_concepts:
                continue
            mask = concept_targets == cid
            mean = F.normalize(c_norm[mask].mean(dim=0), dim=0)
            if self.concept_count[cid] <= 0:
                self.concept_proto[cid] = mean
            else:
                self.concept_proto[cid] = F.normalize(
                    self.momentum * self.concept_proto[cid] + (1.0 - self.momentum) * mean,
                    dim=0
                )
            self.concept_count[cid] += int(mask.sum().item())

    def _pull_loss(self, feat, targets, proto, count, num_proto):
        targets = targets.long()
        valid = (targets >= 0) & (targets < num_proto)
        if not valid.any():
            return feat.new_tensor(0.0)
        valid_count = count[targets.clamp(0, num_proto - 1)] > 0
        valid = valid & valid_count
        if not valid.any():
            return feat.new_tensor(0.0)
        feat_norm = F.normalize(feat[valid], dim=-1)
        proto_norm = F.normalize(proto[targets[valid]], dim=-1)
        return 1.0 - torch.sum(feat_norm * proto_norm.detach(), dim=-1).mean()

    def _proto_ce(self, feat, targets, proto, count, temperature):
        active = torch.nonzero(count > 0, as_tuple=False).flatten()
        if active.numel() <= 1:
            return feat.new_tensor(0.0)
        targets = targets.long()
        valid = torch.zeros_like(targets, dtype=torch.bool)
        for a in active.detach().cpu().tolist():
            valid = valid | (targets == int(a))
        if not valid.any():
            return feat.new_tensor(0.0)
        active = active.to(feat.device)
        feat_norm = F.normalize(feat[valid], dim=-1)
        proto_norm = F.normalize(proto[active], dim=-1)
        logits = torch.matmul(feat_norm, proto_norm.t()) / temperature
        local_targets = torch.zeros_like(targets[valid])
        for pos, proto_id in enumerate(active):
            local_targets[targets[valid] == proto_id] = pos
        return F.cross_entropy(logits, local_targets.long())

    def loss_and_update(self, q_feat, task_targets, concept_feat, concept_targets, args):
        if getattr(args, 'tcp_update_before_loss', True):
            self.update(q_feat, task_targets, concept_feat, concept_targets)

        loss_task = self._pull_loss(q_feat, task_targets, self.task_proto, self.task_count, self.num_tasks)
        loss_concept = self._pull_loss(concept_feat, concept_targets, self.concept_proto, self.concept_count, self.num_concepts)
        loss_task_ce = self._proto_ce(q_feat, task_targets, self.task_proto, self.task_count, args.tcp_temp)
        loss_concept_ce = self._proto_ce(concept_feat, concept_targets, self.concept_proto, self.concept_count, args.tcp_temp)
        loss_ce = 0.5 * (loss_task_ce + loss_concept_ce)

        if not getattr(args, 'tcp_update_before_loss', True):
            self.update(q_feat, task_targets, concept_feat, concept_targets)

        loss = (
            args.tcp_task_weight * loss_task
            + args.tcp_concept_weight * loss_concept
            + args.tcp_contrast_weight * loss_ce
        )
        log = {
            'tcp_task': float(loss_task.detach().cpu().item()),
            'tcp_concept': float(loss_concept.detach().cpu().item()),
            'tcp_contrast': float(loss_ce.detach().cpu().item()),
        }
        return loss, log


def build_or_load_tcp_bank(args, train_set, task, step):
    bank = TaskConceptPrototypeBank(
        embed_dim=512,
        num_tasks=int(getattr(args, 'total_incremental_tasks', 4)),
        num_concepts=_infer_num_concepts(train_set.label_to_ix),
        momentum=float(args.tcp_momentum)
    ).to(device)
    if task == 0 and step == 0:
        return bank
    if step > 0:
        prev_task, prev_step = task, step - 1
    else:
        prev_task, prev_step = task - 1, int(getattr(args, 'total_incremental_steps', 6)) - 1
    path = _tc_proto_path(args, prev_task, prev_step)
    if os.path.exists(path):
        state = _safe_torch_load(path, map_location='cpu')
        bank.load_state_dict(state)
    else:
        print('[WARN] Previous TCP prototype file not found: {}'.format(path))
    return bank


def _make_concept_feature(out_dict, args):
    if getattr(args, 'tcp_concept_feature', 'event') == 'fused':
        return out_dict['fused']
    if out_dict.get('audio_event', None) is None:
        return out_dict['visual_event']
    if out_dict.get('visual_event', None) is None:
        return out_dict['audio_event']
    return F.normalize(0.5 * (out_dict['audio_event'] + out_dict['visual_event']), dim=-1)

def train(args, task, step, train_data_set, val_data_set, exemplar_set):
    """Train one inner step with optional HD and TCP modules.

    Switches:
      --use_hd  : QBER-aware Historical Distillation from the previous checkpoint.
      --use_tcp : outer-task / concept prototype alignment.
    """
    feature_dim = 512
    num_classes = train_data_set.num_current_step_ans
    prototypes = torch.zeros(num_classes, feature_dim).to(device)

    train_loader = DataLoader(
        train_data_set,
        batch_size=args.train_batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        shuffle=True
    )
    val_loader = DataLoader(
        val_data_set,
        batch_size=args.infer_batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        shuffle=False
    )

    step_out_ans_num = train_data_set.num_current_step_ans
    vocab_size = train_data_set.num_current_step_que
    step_per_task = int(getattr(args, 'total_incremental_steps', 6))
    first_step = (task == 0 and step == 0)

    old_model = None
    last_step_out_class_num = 0

    if first_step:
        model = QARC(args, step_out_ans_num, vocab_size)
    else:
        if step == 0:
            prev_task, prev_step = task - 1, step_per_task - 1
        else:
            prev_task, prev_step = task, step - 1
        prev_path = _checkpoint_path(args, prev_task, prev_step)
        model = _safe_torch_load(prev_path, map_location=device)
        old_model = _safe_torch_load(prev_path, map_location=device)
        _freeze_model(old_model)

        model.incremental_classifier(step_out_ans_num)
        model.question_encoder.incremental_vocab(vocab_size)

        print('actual size of exemplar set: {}'.format(exemplar_set.__len__()))
        exemplar_loader = DataLoader(
            exemplar_set,
            batch_size=min(args.exemplar_batch_size, max(1, exemplar_set.__len__())),
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False,
            shuffle=True
        )
        last_step_out_class_num = train_data_set.last_step_out_ans_num[-2]

    model = model.to(device)

    label_to_task = build_label_to_task_tensor(args, train_data_set).to(device)
    tcp_bank = None
    if args.modality == 'audio-visual' and getattr(args, 'use_tcp', False):
        tcp_bank = build_or_load_tcp_bank(args, train_data_set, task, step)

    opt = build_optimizer(args, model)

    train_loss_list = []
    val_acc_list = []
    best_val_res = -1.0

    for epoch in range(args.max_epoches):
        train_loss = 0.0
        num_steps = 0
        model.train()
        if first_step:
            iterator = tqdm(train_loader)
        else:
            iterator = tzip(train_loader, cycle(exemplar_loader))

        for samples in iterator:
            if first_step:
                audio, visual, ques, labels, _ids, sem_labels = samples
                labels = labels.to(device).long()
                sem_labels = sem_labels.to(device).long()

                if args.modality == 'visual':
                    visual = visual.to(device)
                    out = model(visual=visual)
                    loss = CE_loss(step_out_ans_num, out, labels)
                elif args.modality == 'audio':
                    audio = audio.to(device)
                    out = model(audio=audio)
                    loss = CE_loss(step_out_ans_num, out, labels)
                else:
                    visual = visual.to(device)
                    audio = audio.to(device)
                    ques = ques.to(device)
                    out_dict = _forward_av_details(model, audio, visual, ques)
                    out = out_dict['logits']
                    features = out_dict['fused']
                    reasoning_experts = out_dict['reasoning_experts']
                    reasoning_gates = out_dict['reasoning_gates']

                    loss_ce = CE_loss(step_out_ans_num, out, labels)
                    loss_reason = out.new_tensor(0.0)
                    if getattr(args, 'use_arc', True):
                        loss_reason = reasoning_compact_loss(
                            reasoning_experts,
                            reasoning_gates,
                            labels,
                            model.answer_reasoning_prototypes,
                            model.answer_reasoning_counts
                        )

                    loss_tcp = out.new_tensor(0.0)
                    if tcp_bank is not None:
                        q_targets = semantic_label_to_task(args, sem_labels, label_to_task)
                        concept_targets = sem_labels.long()
                        concept_feat = _make_concept_feature(out_dict, args)
                        loss_tcp, _ = tcp_bank.loss_and_update(
                            q_feat=out_dict['question'],
                            task_targets=q_targets,
                            concept_feat=concept_feat,
                            concept_targets=concept_targets,
                            args=args
                        )

                    loss = loss_ce + args.arc_compact_weight * loss_reason + loss_tcp
            else:
                curr, prev = samples
                audio, visual, ques, labels, _ids, sem_labels = curr
                labels_global = labels.to(device).long()
                sem_labels = sem_labels.to(device).long()

                exemplar_audio, exemplar_visual, exemplar_ques, exemplar_labels, _ex_ids, exemplar_sem_labels = prev
                exemplar_labels = exemplar_labels.to(device).long()
                exemplar_sem_labels = exemplar_sem_labels.to(device).long()

                data_batch_size = labels_global.shape[0]
                exemplar_data_batch_size = exemplar_labels.shape[0]

                if args.modality == 'visual':
                    total_visual = torch.cat((visual, exemplar_visual), dim=0).to(device)
                    out = model(visual=total_visual)
                    curr_out = out[:data_batch_size, :step_out_ans_num]
                    prev_out = out[data_batch_size:data_batch_size + exemplar_data_batch_size, :step_out_ans_num]
                    loss_curr = CE_loss(step_out_ans_num, curr_out, labels_global)
                    loss_prev = CE_loss(step_out_ans_num, prev_out, exemplar_labels)
                    loss = (loss_curr * data_batch_size + loss_prev * exemplar_data_batch_size) / (data_batch_size + exemplar_data_batch_size)
                elif args.modality == 'audio':
                    total_audio = torch.cat((audio, exemplar_audio), dim=0).to(device)
                    out = model(audio=total_audio)
                    curr_out = out[:data_batch_size, :step_out_ans_num]
                    prev_out = out[data_batch_size:data_batch_size + exemplar_data_batch_size, :step_out_ans_num]
                    loss_curr = CE_loss(step_out_ans_num, curr_out, labels_global)
                    loss_prev = CE_loss(step_out_ans_num, prev_out, exemplar_labels)
                    loss = (loss_curr * data_batch_size + loss_prev * exemplar_data_batch_size) / (data_batch_size + exemplar_data_batch_size)
                else:
                    total_visual = torch.cat((visual, exemplar_visual), dim=0).to(device)
                    total_audio = torch.cat((audio, exemplar_audio), dim=0).to(device)
                    total_ques = torch.cat((ques, exemplar_ques), dim=0).to(device)
                    total_sem_labels = torch.cat((sem_labels, exemplar_sem_labels), dim=0).long()

                    out_dict = _forward_av_details(model, total_audio, total_visual, total_ques)
                    out = out_dict['logits']
                    features = out_dict['fused']
                    reasoning_experts = out_dict['reasoning_experts']
                    reasoning_gates = out_dict['reasoning_gates']

                    curr_out = out[:data_batch_size, :step_out_ans_num]
                    loss_curr = CE_loss(step_out_ans_num, curr_out, labels_global)
                    prev_out = out[data_batch_size:data_batch_size + exemplar_data_batch_size, :step_out_ans_num]
                    loss_prev = CE_loss(step_out_ans_num, prev_out, exemplar_labels)
                    loss_CE = (loss_curr * data_batch_size + loss_prev * exemplar_data_batch_size) / (
                        data_batch_size + exemplar_data_batch_size
                    )

                    loss_proto = out.new_tensor(0.0)
                    if getattr(args, 'use_proto', True):
                        feat_curr = features[:data_batch_size]
                        labels_curr = labels_global
                        proto = prototypes[labels_curr]
                        loss_proto = F.mse_loss(feat_curr, proto)
                        with torch.no_grad():
                            for i in range(feat_curr.size(0)):
                                y = labels_curr[i]
                                prototypes[y] = args.proto_momentum * prototypes[y] + (1 - args.proto_momentum) * feat_curr[i]

                    loss_reason = out.new_tensor(0.0)
                    if getattr(args, 'use_arc', True):
                        total_reason_labels = torch.cat([labels_global, exemplar_labels], dim=0)
                        loss_reason = reasoning_compact_loss(
                            reasoning_experts,
                            reasoning_gates,
                            total_reason_labels,
                            model.answer_reasoning_prototypes,
                            model.answer_reasoning_counts
                        )

                    loss_hd = out.new_tensor(0.0)
                    if getattr(args, 'use_hd', False) and old_model is not None:
                        with torch.no_grad():
                            old_ques = _sanitize_question_for_old_model(total_ques, old_model)
                            old_out_dict = _forward_av_details(old_model, total_audio, total_visual, old_ques)
                        hd_mask = None
                        if getattr(args, 'hd_on_exemplars_only', True):
                            hd_mask = torch.zeros(total_ques.size(0), dtype=torch.bool, device=device)
                            hd_mask[data_batch_size:data_batch_size + exemplar_data_batch_size] = True
                        loss_hd, _ = historical_distillation_loss(
                            new_out=out_dict,
                            old_out=old_out_dict,
                            old_classes=last_step_out_class_num,
                            mask=hd_mask,
                            args=args
                        )

                    loss_tcp = out.new_tensor(0.0)
                    if tcp_bank is not None:
                        q_targets = semantic_label_to_task(args, total_sem_labels, label_to_task)
                        concept_targets = total_sem_labels.long()
                        concept_feat = _make_concept_feature(out_dict, args)
                        loss_tcp, _ = tcp_bank.loss_and_update(
                            q_feat=out_dict['question'],
                            task_targets=q_targets,
                            concept_feat=concept_feat,
                            concept_targets=concept_targets,
                            args=args
                        )

                    loss = (
                        loss_CE
                        + args.alpha_proto * loss_proto
                        + args.arc_compact_weight * loss_reason
                        + loss_hd
                        + loss_tcp
                    )

            model.zero_grad()
            loss.backward()
            opt.step()

            if args.modality == 'audio-visual' and getattr(args, 'use_qcas', True):
                if first_step:
                    model.update_answer_memory(
                        features=features,
                        labels=labels,
                        momentum=args.qcas_proto_momentum
                    )
                else:
                    memory_features = torch.cat([
                        features[:data_batch_size],
                        features[data_batch_size:data_batch_size + exemplar_data_batch_size]
                    ], dim=0)
                    memory_labels = torch.cat([labels_global, exemplar_labels], dim=0)
                    model.update_answer_memory(
                        features=memory_features,
                        labels=memory_labels,
                        momentum=args.qcas_proto_momentum
                    )

            if args.modality == 'audio-visual' and getattr(args, 'use_arc', True):
                if first_step:
                    model.update_reasoning_memory(
                        reasoning_experts=reasoning_experts,
                        reasoning_gates=reasoning_gates,
                        labels=labels,
                        momentum=args.arc_momentum
                    )
                else:
                    memory_reason_labels = torch.cat([labels_global, exemplar_labels], dim=0)
                    model.update_reasoning_memory(
                        reasoning_experts=reasoning_experts,
                        reasoning_gates=reasoning_gates,
                        labels=memory_reason_labels,
                        momentum=args.arc_momentum
                    )

            train_loss += loss.item()
            num_steps += 1

        train_loss /= max(1, num_steps)
        train_loss_list.append(train_loss)
        print('Epoch:{} train_loss:{:.5f}'.format(epoch, train_loss), flush=True)

        all_val_out = torch.Tensor([])
        all_val_labels = torch.Tensor([]).long()
        model.eval()
        with torch.no_grad():
            for val_samples in tqdm(val_loader):
                if args.modality == 'visual':
                    val_visual, val_labels, *_ = val_samples
                    val_visual = val_visual.to(device)
                    val_out = model(visual=val_visual)
                elif args.modality == 'audio':
                    val_audio, val_labels, *_ = val_samples
                    val_audio = val_audio.to(device)
                    val_out = model(audio=val_audio)
                else:
                    val_audio, val_visual, val_ques, val_labels, *_ = val_samples
                    val_visual = val_visual.to(device)
                    val_audio = val_audio.to(device)
                    val_ques = val_ques.to(device)
                    val_out = model(audio=val_audio, visual=val_visual, question=val_ques)

                if isinstance(val_out, (tuple, list)):
                    val_out = val_out[0]
                val_out = F.softmax(val_out, dim=-1).detach().cpu()
                all_val_out = torch.cat((all_val_out, val_out), dim=0)
                all_val_labels = torch.cat((all_val_labels, val_labels.long()), dim=0)

        val_res = top_1_acc(all_val_out, all_val_labels)
        val_acc_list.append(val_res)
        print('Epoch:{} val_res:{:.6f} '.format(epoch, val_res), flush=True)

        if val_res > best_val_res:
            best_val_res = val_res
            print('Saving best model at Epoch {}'.format(epoch), flush=True)
            # Save the underlying model only if it is actually wrapped.
            model_to_save = model.module if isinstance(model, nn.DataParallel) else model
            torch.save(model_to_save, _checkpoint_path(args, task, step))
            if tcp_bank is not None:
                torch.save(tcp_bank.state_dict(), _tc_proto_path(args, task, step))

        plt.figure()
        plt.plot(range(len(train_loss_list)), train_loss_list, label='train_loss')
        plt.legend()
        plt.savefig(SAVE_DIR / "fig" / args.dataset / args.modality / f"train_loss_task_{task}_step_{step}.png")
        plt.close()

        plt.figure()
        plt.plot(range(len(val_acc_list)), val_acc_list, label='val_acc')
        plt.legend()
        plt.savefig(SAVE_DIR / "fig" / args.dataset / args.modality / f"val_acc_task_{task}_step_{step}.png")
        plt.close()

        if args.lr_decay:
            adjust_learning_rate(args, opt, epoch)

    if tcp_bank is not None and not os.path.exists(_tc_proto_path(args, task, step)):
        torch.save(tcp_bank.state_dict(), _tc_proto_path(args, task, step))

def _eval_outer_task_testset(args, model, eval_task, total_incremental_steps=6):
    """
    VQACL-style outer-task evaluation.

    对一个外层 task eval_task，依次读取它下面所有 inner step 的 test split，
    将这些 split 的样本合并统计 correct/total，得到：
        Acc(f, D_eval_task^test) = correct / total

    注意：这里不是先计算每个 inner step 的 acc 再平均，而是对同一个外层 task
    下所有 inner step 的样本做 micro aggregation。这对应 VQACL 里的 a_{i,j}。
    """
    model.eval()
    total_correct = 0
    total_num = 0
    inner_step_acc = []  # 仅用于日志分析，不参与 VQACL AP/Forget

    with torch.no_grad():
        for eval_step in range(total_incremental_steps):
            eval_test_set = IncrementalDataset(args=args, mode='test', modality=args.modality)
            eval_test_set.set_incremental_step(eval_task, eval_step)

            eval_loader = DataLoader(
                eval_test_set,
                batch_size=args.infer_batch_size,
                num_workers=args.num_workers,
                pin_memory=True,
                drop_last=False,
                shuffle=False
            )

            step_correct = 0
            step_num = 0
            for test_samples in tqdm(eval_loader, leave=False):
                batch_logits, batch_ans = _forward_test_batch(
                    model, test_samples, args.modality, device
                )
                pred = batch_logits.argmax(dim=1)
                batch_ans = batch_ans.long()

                step_correct += torch.eq(pred, batch_ans).sum().item()
                step_num += batch_ans.numel()

            if step_num > 0:
                inner_step_acc.append(step_correct / step_num)
                total_correct += step_correct
                total_num += step_num
            else:
                inner_step_acc.append(float('nan'))

    outer_acc = total_correct / total_num if total_num > 0 else 0.0
    return outer_acc, inner_step_acc


def detailed_test_vqacl(args, task, step, outer_best_acc_list, total_incremental_steps=6):
    """
    VQACL Table-1-style evaluation.

    正式评估只应该在一个外层 task 的所有 inner steps 训练完之后调用，
    即 step == total_incremental_steps - 1。

    当前外层阶段 j = task 时：
        a_{i,j} = 当前模型在第 i 个外层 task 完整 test set 上的 accuracy
        AP_j = mean_i a_{i,j}, i = 0..j
        Forget_j = mean_i (max_{z<j} a_{i,z} - a_{i,j}), i = 0..j-1

    outer_best_acc_list[i] 维护第 i 个外层 task 在历史外层阶段上的最好 accuracy。
    """
    if step != total_incremental_steps - 1:
        raise ValueError(
            "VQACL-style AP/Forget should be computed only after finishing "
            "all inner steps of the current outer task. "
            f"Got task={task}, step={step}, expected step={total_incremental_steps - 1}."
        )

    print("=====================================")
    print("Start VQACL-style outer-task evaluation...")
    print("=====================================")

    model_path = _checkpoint_path(args, task, step)
    model = _safe_torch_load(model_path, map_location=device)
    model = model.to(device)
    model.eval()

    num_seen_outer_tasks = task + 1

    # 1) 当前模型分别在所有已见外层 task 的完整 test set 上测试，得到 a_{i,j}
    outer_acc_list = []
    outer_inner_acc_list = []
    for eval_task in range(num_seen_outer_tasks):
        outer_acc, inner_step_acc = _eval_outer_task_testset(
            args=args,
            model=model,
            eval_task=eval_task,
            total_incremental_steps=total_incremental_steps
        )
        outer_acc_list.append(float(outer_acc))
        outer_inner_acc_list.append([None if np.isnan(x) else float(x) for x in inner_step_acc])
        print(
            "Current model after outer task {} on outer task {} full test: {:.6f}".format(
                task, eval_task, outer_acc
            )
        )

    # 2) 当前阶段 AP_j：对已见外层 task 做 macro average
    AP = float(np.mean(outer_acc_list))
    print("VQACL-style AP after outer task {}: {:.6f}".format(task, AP))

    # 3) Forget_j：仅对旧外层 task 计算；task==0 时没有旧任务，Forget 不定义
    if len(outer_best_acc_list) < num_seen_outer_tasks:
        outer_best_acc_list.extend([None] * (num_seen_outer_tasks - len(outer_best_acc_list)))

    if task == 0:
        Forget = None
        print("VQACL-style Forget after outer task 0: None")
    else:
        forgetting_list = []
        for eval_task in range(task):  # only old outer tasks: 0..task-1
            best_acc = outer_best_acc_list[eval_task]
            if best_acc is None:
                best_acc = outer_acc_list[eval_task]
            forgetting_list.append(float(best_acc - outer_acc_list[eval_task]))

        Forget = float(np.mean(forgetting_list))
        print("VQACL-style Forget after outer task {}: {:.6f}".format(task, Forget))

    # 4) 更新每个外层 task 的历史最好 performance。
    #    注意：必须在 Forget 计算之后再更新，否则会把当前阶段也计入历史最好。
    for eval_task, curr_acc in enumerate(outer_acc_list):
        if outer_best_acc_list[eval_task] is None:
            outer_best_acc_list[eval_task] = curr_acc
        else:
            outer_best_acc_list[eval_task] = max(outer_best_acc_list[eval_task], curr_acc)

    return AP, Forget, outer_acc_list, outer_inner_acc_list

def build_parser():
    parser = argparse.ArgumentParser(description="Train QARC on Split AVQA.")
    parser.add_argument('--dataset', type=str, default='split_avqa', choices=['split_music-avqa', 'split_avqa'])
    parser.add_argument('--modality', type=str, default='audio-visual', choices=['visual', 'audio', 'audio-visual'])
    parser.add_argument('--audio_train_dir', type=str,
                        default=str(PROJECT_ROOT / "features" / "split_avqa" / "train" / "vggish"), help='audio feats dir')
    parser.add_argument('--visual_train_dir', type=str,
                        default=str(PROJECT_ROOT / "features" / "split_avqa" / "train" / "resnet18"), help='visual feats dir')
    parser.add_argument('--audio_test_dir', type=str,
                        default=str(PROJECT_ROOT / "features" / "split_avqa" / "test" / "vggish"), help='audio feats dir')
    parser.add_argument('--visual_test_dir', type=str,
                        default=str(PROJECT_ROOT / "features" / "split_avqa" / "test" / "resnet18"), help='visual feats dir')
    parser.add_argument('--train_batch_size', type=int, default=128)
    parser.add_argument('--infer_batch_size', type=int, default=16)
    parser.add_argument('--exemplar_batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--max_epoches', type=int, default=120)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--lr_decay', type=bool, default=True)
    parser.add_argument("--milestones", type=int, default=[80], nargs='+', help="")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--memory_size', type=int, default=5000)

    # -------- proto --------
    parser.add_argument('--use_proto', type=bool, default=True)
    parser.add_argument('--proto_momentum', type=float, default=0.9)
    parser.add_argument('--alpha_proto', type=float, default=0.2)
    # -------- QBER-Lite --------
    parser.add_argument('--qber_slots', type=int, default=4, help='number of event slots per modality')
    parser.add_argument('--qber_num_heads', type=int, default=4, help='number of heads in slot attention')
    parser.add_argument('--qber_dropout', type=float, default=0.1, help='dropout used in QBER-Lite')
    parser.add_argument('--qber_num_experts', type=int, default=4, help='number of routing experts in QBER-Lite')
    # -------- Retained adapter settings --------
    parser.add_argument('--use_tcm', type=str2bool, default=False,
                        help='legacy flag; only False is supported after removing template routing')
    parser.add_argument('--tcm_max_steps', type=int, default=24)
    parser.add_argument('--tcm_rank', type=int, default=8)
    parser.add_argument('--tcm_scale', type=float, default=1.0)
    parser.add_argument('--lr_shared', type=float, default=1e-4)
    # -------- QCAS --------
    parser.add_argument('--use_qcas', type=bool, default=True)
    parser.add_argument('--qcas_prior_weight', type=float, default=0.3)#0.3
    parser.add_argument('--qcas_proto_weight', type=float, default=0.2)#0.2
    parser.add_argument('--qcas_proto_temp', type=float, default=0.15)#0.07
    parser.add_argument('--qcas_proto_momentum', type=float, default=0.9)#0.9
    parser.add_argument('--use_arc', type=bool, default=False)
    parser.add_argument('--arc_weight', type=float, default=0.2)
    parser.add_argument('--arc_temp', type=float, default=0.07)
    parser.add_argument('--arc_compact_weight', type=float, default=0.1)
    parser.add_argument('--arc_momentum', type=float, default=0.9)


    # -------- Evidence-aware Consistency Distillation(ECD) --------
    parser.add_argument('--use_hd', type=str2bool, default=True,
                        help='enable QBER-aware historical distillation')
    parser.add_argument('--hd_on_exemplars_only', type=str2bool, default=True,
                        help='apply HD only to replay exemplars; safer for new-task learning')
    parser.add_argument('--hd_kd_temp', type=float, default=2.0)
    parser.add_argument('--hd_logit_weight', type=float, default=0.5)
    parser.add_argument('--hd_fused_weight', type=float, default=0.2)
    parser.add_argument('--hd_event_weight', type=float, default=0.2)
    parser.add_argument('--use_tcp', type=str2bool, default=False,
                        help='enable outer-task/concept prototype alignment')
    parser.add_argument('--tcp_task_weight', type=float, default=0.1)
    parser.add_argument('--tcp_concept_weight', type=float, default=0.1)
    parser.add_argument('--tcp_contrast_weight', type=float, default=0.05)
    parser.add_argument('--tcp_temp', type=float, default=0.07)
    parser.add_argument('--tcp_momentum', type=float, default=0.9)
    parser.add_argument('--tcp_update_before_loss', type=str2bool, default=True)
    parser.add_argument('--tcp_concept_feature', type=str, default='event', choices=['event', 'fused'])

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.use_tcm:
        parser.error("Stage-specific TCM routing was removed; use --use_tcm False.")
    # The supplied research files implement only Split AVQA with both modalities.
    if args.dataset != 'split_avqa' or args.modality != 'audio-visual':
        parser.error('This release implements Split AVQA with audio-visual inputs only.')
    required = [DATA_DIR / 'label_dict_6_20.json', DATA_DIR / 'task_partition_6_20.json']
    required += [DATA_DIR / f'{split}_{task}.json'
                 for split in ('train', 'val', 'test')
                 for task in ('Come_From', 'Happening', 'Where', 'Which')]
    required += [args.audio_train_dir, args.visual_train_dir, args.audio_test_dir, args.visual_test_dir]
    missing = [str(path) for path in required if not os.path.exists(path)]
    if missing:
        parser.error('Missing dataset files or feature directories:\n  ' + '\n  '.join(missing))
    print(args)

    total_incremental_tasks = 4
    total_incremental_steps = 6
    classes_per_step = 20
    all_class_num = 120
    args.all_class_num = all_class_num #
    args.total_incremental_tasks = total_incremental_tasks
    args.total_incremental_steps = total_incremental_steps
    setup_seed(args.seed)

    print('Training start time: {}'.format(datetime.now()))

    train_set = IncrementalDataset(args=args, mode='train', modality=args.modality)
    exemplar_set = ReplayDataset(args=args, modality=args.modality)

    task_best_acc_list = []


    ckpts_root = SAVE_DIR / args.dataset / args.modality
    figs_root = SAVE_DIR / "fig" / args.dataset / args.modality

    ckpts_root.mkdir(parents=True, exist_ok=True)
    figs_root.mkdir(parents=True, exist_ok=True)
    performance_data_list = {}

    for task in range(total_incremental_tasks):
        for step in range(total_incremental_steps):
            train_set.set_incremental_step(task, step)

            val_set = IncrementalDataset(args=args, mode='val', modality=args.modality)
            val_set.set_incremental_step(task, step)

            exemplar_set._set_incremental_step_(task, step, classes_per_step, task * all_class_num + classes_per_step * step)

            print('Incremental step: {}_{}'.format(task, step))

            train(args, task, step, train_set, val_set, exemplar_set)

            # VQACL-style AP/Forget: only evaluate after finishing all inner steps
            # of the current outer linguistic/question-type task.
            if step == total_incremental_steps - 1:
                AP, Forget, outer_acc_list, outer_inner_acc_list = detailed_test_vqacl(
                    args=args,
                    task=task,
                    step=step,
                    outer_best_acc_list=task_best_acc_list,
                    total_incremental_steps=total_incremental_steps
                )

                performance_data_list[f'outer_task_{task}_AP'] = AP
                performance_data_list[f'outer_task_{task}_Forget'] = Forget
                performance_data_list[f'outer_task_{task}_outer_acc_list'] = outer_acc_list
                performance_data_list[f'outer_task_{task}_inner_step_acc_for_debug'] = outer_inner_acc_list

                # Final Table-1-style numbers are the values after the last outer task.
                if task == total_incremental_tasks - 1:
                    performance_data_list['Final_AP'] = AP
                    performance_data_list['Final_Forget'] = Forget

                print('VQACL-style AP: {:.6f}'.format(AP))
                if Forget is None:
                    print('VQACL-style Forget: None')
                else:
                    print('VQACL-style Forget: {:.6f}'.format(Forget))

                with open(figs_root / "performance_data.json", 'w') as f:
                    json.dump(performance_data_list, f, indent=4)


if __name__ == "__main__":
    main()
