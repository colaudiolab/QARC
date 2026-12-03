"""QARC model and event-reasoning components.

The original training framework was adapted from AVQACL. Internal parameter
names are retained for compatibility with the research implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuestionEncoder(nn.Module):

    def __init__(self, qst_vocab_size, word_embed_size=512, embed_size=512, num_layers=1, hidden_size=512):
        super(QuestionEncoder, self).__init__()
        self.word2vec = nn.Embedding(qst_vocab_size, word_embed_size)
        self.tanh = nn.Tanh()
        self.lstm = nn.LSTM(word_embed_size, hidden_size, num_layers)
        self.fc = nn.Linear(2 * num_layers * hidden_size, embed_size)  # 2 for hidden and cell states

    def forward(self, question):
        qst_vec = self.word2vec(question)  # [batch_size, max_qst_length=30, word_embed_size=300]
        qst_vec = self.tanh(qst_vec)
        qst_vec = qst_vec.transpose(0, 1)  # [max_qst_length=30, batch_size, word_embed_size=300]
        self.lstm.flatten_parameters()
        _, (hidden, cell) = self.lstm(qst_vec)  # [num_layers=2, batch_size, hidden_size=512]
        qst_feature = torch.cat((hidden, cell), 2)  # [num_layers=2, batch_size, 2*hidden_size=1024]
        qst_feature = qst_feature.transpose(0, 1)  # [batch_size, num_layers=2, 2*hidden_size=1024]
        qst_feature = qst_feature.reshape(qst_feature.size()[0], -1)  # [batch_size, 2*num_layers*hidden_size=2048]
        qst_feature = self.tanh(qst_feature)
        qst_feature = self.fc(qst_feature)  # [batch_size, embed_size]

        return qst_feature

    def incremental_vocab(self, vocab_size):
        new_word2vec = nn.Embedding(vocab_size, 512).to(self.word2vec.weight.device)
        new_word2vec.weight.data[:self.word2vec.weight.size(0)] = self.word2vec.weight.data
        nn.init.kaiming_uniform_(new_word2vec.weight.data[self.word2vec.weight.size(0):])
        self.word2vec = new_word2vec

class StepAdapterBank(nn.Module):
    """
    Per-step low-rank adapters with question-conditioned mixing weights.
    residual(x) = sum_k alpha_k(x) * Up_k(Down_k(x))
    """
    def __init__(self, in_dim, out_dim, max_steps=24, rank=8, scale=1.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.max_steps = max_steps
        self.rank = rank
        self.scale = scale

        self.down_list = nn.ModuleList([
            nn.Linear(in_dim, rank, bias=False) for _ in range(max_steps)
        ])
        self.up_list = nn.ModuleList([
            nn.Linear(rank, out_dim, bias=False) for _ in range(max_steps)
        ])

        for down, up in zip(self.down_list, self.up_list):
            nn.init.kaiming_uniform_(down.weight, a=5 ** 0.5)
            nn.init.zeros_(up.weight)

        self.current_step = 0
        self.active_steps = 1

    def set_step(self, step_id: int):
        self.current_step = int(step_id)
        self.active_steps = max(self.active_steps, self.current_step + 1)

    def freeze_old(self, train_current_only=True):
        for idx, (down, up) in enumerate(zip(self.down_list, self.up_list)):
            req = (idx == self.current_step) if train_current_only else (idx < self.active_steps)
            for p in down.parameters():
                p.requires_grad = req
            for p in up.parameters():
                p.requires_grad = req

    def forward(self, x, alpha):
        """
        x: [B, D]
        alpha: [B, active_steps]
        return: [B, out_dim]
        """
        residual = 0.0
        for idx in range(self.active_steps):
            delta = self.up_list[idx](self.down_list[idx](x)) * self.scale
            residual = residual + alpha[:, idx:idx+1] * delta
        return residual

class QBER(nn.Module):
    """
    Question-conditioned Bipartite Event Reasoner (lite version)

    Inputs:
        audio_seq:  [B, T, 512]
        visual_seq: [B, T, 512]
        q:          [B, 512]

    Outputs:
        combined_feature: [B, 512]
        attn_a_weights:   [B, T]
        attn_v_weights:   [B, T]
        audio_event_feat: [B, 512]
        visual_event_feat:[B, 512]
    """
    def __init__(self, dim=512, num_slots=4, num_heads=4, dropout=0.1, num_experts=4, args=None):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.num_experts = num_experts

        # learnable slot banks
        self.audio_slot_bank = nn.Parameter(torch.randn(num_slots, dim) * 0.02)
        self.visual_slot_bank = nn.Parameter(torch.randn(num_slots, dim) * 0.02)

        # question -> slot initialization
        self.q_to_audio_slots = nn.Linear(dim, num_slots * dim)
        self.q_to_visual_slots = nn.Linear(dim, num_slots * dim)
        # Shared low-rank residuals (adapter bank retained for checkpoint compatibility).
        if getattr(args, "use_tcm", False):
            raise ValueError("Stage-specific TCM routing is not supported in this cleaned release.")
        self.tcm_max_steps = getattr(args, 'tcm_max_steps', 24) if 'args' in locals() else 24
        self.tcm_rank = getattr(args, 'tcm_rank', 8) if 'args' in locals() else 8
        self.tcm_scale = getattr(args, 'tcm_scale', 1.0) if 'args' in locals() else 1.0

        self.q_to_audio_slots_adapter = StepAdapterBank(
            in_dim=dim, out_dim=num_slots * dim,
            max_steps=self.tcm_max_steps, rank=self.tcm_rank, scale=self.tcm_scale
        )
        self.q_to_visual_slots_adapter = StepAdapterBank(
            in_dim=dim, out_dim=num_slots * dim,
            max_steps=self.tcm_max_steps, rank=self.tcm_rank, scale=self.tcm_scale
        )
        self.q_match_proj_adapter = StepAdapterBank(
            in_dim=dim, out_dim=dim,
            max_steps=self.tcm_max_steps, rank=self.tcm_rank, scale=self.tcm_scale
        )
        self.router_adapter = StepAdapterBank(
            in_dim=dim, out_dim=num_experts,
            max_steps=self.tcm_max_steps, rank=self.tcm_rank, scale=self.tcm_scale
        )
        self.q_out_proj_adapter = StepAdapterBank(
            in_dim=dim, out_dim=dim,
            max_steps=self.tcm_max_steps, rank=self.tcm_rank, scale=self.tcm_scale
        )

        self.current_tcm_step = 0
        self.active_tcm_steps = 1

        # event extraction
        self.audio_slot_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.visual_slot_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        self.audio_ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.visual_ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.audio_norm1 = nn.LayerNorm(dim)
        self.audio_norm2 = nn.LayerNorm(dim)
        self.visual_norm1 = nn.LayerNorm(dim)
        self.visual_norm2 = nn.LayerNorm(dim)

        # question-conditioned bipartite binder
        self.a_match_proj = nn.Linear(dim, dim)
        self.v_match_proj = nn.Linear(dim, dim)
        self.q_match_proj = nn.Linear(dim, dim)

        self.pair_mlp = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

        # experts
        self.temporal_proj = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.align_proj = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

        self.router = nn.Linear(dim, num_experts)
        self.q_out_proj = nn.Linear(dim, dim)
        self.out_norm = nn.LayerNorm(dim)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, audio_seq, visual_seq, q):
        B, Ta, D = audio_seq.shape
        _, Tv, _ = visual_seq.shape

        # ---------- 1) question-conditioned event slot extraction ----------
        # Default research configuration uses only adapter 0. Its routing weight is 1.
        if self.active_tcm_steps != 1:
            raise ValueError("This release supports checkpoints with one active adapter only.")
        alpha = q.new_ones((B, 1))

        a_init = (self.q_to_audio_slots(q) + self.q_to_audio_slots_adapter(q, alpha)).view(B, self.num_slots, D)
        v_init = (self.q_to_visual_slots(q) + self.q_to_visual_slots_adapter(q, alpha)).view(B, self.num_slots, D)

        a_queries = a_init + self.audio_slot_bank.unsqueeze(0)     # [B, K, D]
        v_queries = v_init + self.visual_slot_bank.unsqueeze(0)    # [B, K, D]

        a_slots, a_attn = self.audio_slot_attn(
            query=a_queries, key=audio_seq, value=audio_seq, need_weights=True
        )  # a_attn: [B, K, Ta]
        a_slots = self.audio_norm1(a_slots + a_queries)
        a_slots = self.audio_norm2(a_slots + self.audio_ffn(a_slots))

        v_slots, v_attn = self.visual_slot_attn(
            query=v_queries, key=visual_seq, value=visual_seq, need_weights=True
        )  # v_attn: [B, K, Tv]
        v_slots = self.visual_norm1(v_slots + v_queries)
        v_slots = self.visual_norm2(v_slots + self.visual_ffn(v_slots))

        # averaged temporal importance for compatibility with old interface
        attn_a_weights = a_attn.mean(dim=1)   # [B, Ta]
        attn_v_weights = v_attn.mean(dim=1)   # [B, Tv]

        # ---------- 2) question-conditioned bipartite event binding ----------
        q_ctx = (self.q_match_proj(q) + self.q_match_proj_adapter(q, alpha)).unsqueeze(1)  # [B, 1, D]
        a_match = F.normalize(self.a_match_proj(a_slots + q_ctx), dim=-1)
        v_match = F.normalize(self.v_match_proj(v_slots + q_ctx), dim=-1)

        sim = torch.matmul(a_match, v_match.transpose(1, 2)) / (D ** 0.5)  # [B, K, K]
        pair_prob = F.softmax(sim.reshape(B, -1), dim=-1).view(B, self.num_slots, self.num_slots)

        a_expand = a_slots.unsqueeze(2).expand(-1, -1, self.num_slots, -1)   # [B,K,K,D]
        v_expand = v_slots.unsqueeze(1).expand(-1, self.num_slots, -1, -1)   # [B,K,K,D]
        pair_feat = torch.cat(
            [a_expand, v_expand, a_expand * v_expand, torch.abs(a_expand - v_expand)],
            dim=-1
        )  # [B,K,K,4D]
        pair_feat = self.pair_mlp(pair_feat)  # [B,K,K,D]

        z_bind = (pair_prob.unsqueeze(-1) * pair_feat).sum(dim=(1, 2))  # [B,D]

        # ---------- 3) experts ----------
        # temporal expert: use slot-averaged attention to re-pool original sequences
        a_time = torch.sum(attn_a_weights.unsqueeze(-1) * audio_seq, dim=1)   # [B,D]
        v_time = torch.sum(attn_v_weights.unsqueeze(-1) * visual_seq, dim=1)  # [B,D]
        z_temporal = self.temporal_proj(
            torch.cat([a_time, v_time, a_time * v_time, torch.abs(a_time - v_time)], dim=-1)
        )

        # alignment expert: matched slot summaries
        a_slot_w = pair_prob.sum(dim=2)  # [B,K]
        v_slot_w = pair_prob.sum(dim=1)  # [B,K]
        a_align = torch.sum(a_slot_w.unsqueeze(-1) * a_slots, dim=1)  # [B,D]
        v_align = torch.sum(v_slot_w.unsqueeze(-1) * v_slots, dim=1)  # [B,D]
        z_align = self.align_proj(
            torch.cat([a_align, v_align, a_align * v_align, torch.abs(a_align - v_align)], dim=-1)
        )

        # global expert: coarse event summaries
        a_global = a_slots.mean(dim=1)  # [B,D]
        v_global = v_slots.mean(dim=1)  # [B,D]
        z_global = self.global_proj(
            torch.cat([a_global, v_global, a_global * v_global, torch.abs(a_global - v_global)], dim=-1)
        )

        # router over experts
        experts = torch.stack([z_bind, z_temporal, z_align, z_global], dim=1)  # [B,4,D]
        gate_logits = self.router(q) + self.router_adapter(q, alpha)
        gate = F.softmax(gate_logits, dim=-1)  # [B,4]
        z = torch.sum(gate.unsqueeze(-1) * experts, dim=1)  # [B,D]

        q_residual = self.q_out_proj(q) + self.q_out_proj_adapter(q, alpha)
        combined_feature = self.out_norm(self.out_dropout(z) + q_residual)

        # event-level summaries returned for compatibility with your train code
        audio_event_feat = a_align
        visual_event_feat = v_align

        return combined_feature, attn_a_weights, attn_v_weights, audio_event_feat, visual_event_feat, experts, gate

class QARC(nn.Module):
    def __init__(self, args, step_out_ans_num, vocab_size):
        super(QARC, self).__init__()
        self.args = args
        self.modality = args.modality
        self.vocab_size = vocab_size
        self.num_ans = step_out_ans_num

        if self.modality != 'visual' and self.modality != 'audio' and self.modality != 'audio-visual':
            raise ValueError('modality must be \'visual\', \'audio\' or \'audio-visual\'')
        if self.modality == 'visual':
            self.visual_proj = nn.Linear(768, 768)
        elif self.modality == 'audio':
            self.audio_proj = nn.Linear(768, 768)
        else:
            self.fc_a1 = nn.Linear(128, 512)
            self.fc_a2 = nn.Linear(512, 512)

            self.question_encoder = QuestionEncoder(self.vocab_size)

            # -------- QBER-Lite --------
            self.qber = QBER(
                dim=512,
                num_slots=getattr(args, 'qber_slots', 4),
                num_heads=getattr(args, 'qber_num_heads', 4),
                dropout=getattr(args, 'qber_dropout', 0.1),
                num_experts=getattr(args, 'qber_num_experts', 4),
                args=args,
            )

            self.tanh = nn.Tanh()
            self.fc_ans = nn.Linear(512, self.num_ans)
            self.classifier = self.fc_ans
            # -------- QASC: Question-conditioned Answer Space Calibration --------
            self.use_qcas = getattr(args, 'use_qcas', True)
            self.qcas_prior_weight = getattr(args, 'qcas_prior_weight', 0.3)
            self.qcas_proto_weight = getattr(args, 'qcas_proto_weight', 0.2)
            self.qcas_proto_temp = getattr(args, 'qcas_proto_temp', 0.07)

            self.answer_prior_head = nn.Linear(512, self.num_ans)
            nn.init.kaiming_uniform_(self.answer_prior_head.weight)
            self.answer_prior_head.bias.data.zero_()

            self.register_buffer('answer_prototypes', torch.zeros(self.num_ans, 512))
            self.register_buffer('answer_proto_counts', torch.zeros(self.num_ans))

            # -------- ARC: Answer Reasoning Composition --------
            self.use_arc = getattr(args, 'use_arc', True)
            self.arc_weight = getattr(args, 'arc_weight', 0.2)
            self.arc_temp = getattr(args, 'arc_temp', 0.07)
            self.num_reasoning_experts = 4

            self.register_buffer(
                'answer_reasoning_prototypes',
                torch.zeros(self.num_ans, self.num_reasoning_experts, 512)
            )
            self.register_buffer(
                'answer_reasoning_counts',
                torch.zeros(self.num_ans, self.num_reasoning_experts)
            )

    def forward(self, audio, visual, question, out_logits=True, out_features=False, out_features_norm=False,
                out_reasoning_features=False, out_feature_before_fusion=False, que_feature=False):
        if self.modality == 'visual':
            if visual is None:
                raise ValueError('input frames are None when modality contains visual')
            visual_feature = torch.mean(visual, dim=1)
            visual_feature = F.relu(self.visual_proj(visual_feature))
            logits = self.classifier(visual_feature)
        elif self.modality == 'audio':
            if audio is None:
                raise ValueError('input audio are None when modality contains audio')
            audio_feature = F.relu(self.audio_proj(audio))
            logits = self.classifier(audio_feature)
            outputs = ()
            return outputs
        else:
            if visual is None:
                raise ValueError('input frames are None when modality contains visual')
            if audio is None:
                raise ValueError('input audio are None when modality contains audio')

            # ---------- question ----------
            qst_feature = self.question_encoder(question)   # [B, 512]

            # ---------- audio ----------
            audio_feat = F.relu(self.fc_a1(audio))
            audio_feat = self.fc_a2(audio_feat)             # [B, T, 512]

            # Project audio and retain the visual sequence for QBER.
            audio_seq = audio_feat                          # [B, T, 512]
            visual_seq = visual                             # [B, T, 512]

            # ---------- QBER-Lite ----------
            combined_feature, _, _, audio_feat_att, visual_feat_att, reasoning_experts, reasoning_gates = \
                self.qber(audio_seq=audio_seq, visual_seq=visual_seq, q=qst_feature)

            combined_feature = self.tanh(combined_feature)
            reasoning_experts = F.normalize(reasoning_experts, dim=-1)

            base_logits = self.classifier(combined_feature)  # [B, C]
            out_qa = base_logits

            if self.use_qcas:
                # question-conditioned answer prior
                prior_logits = self.answer_prior_head(qst_feature)  # [B, C]

                # answer prototype logits
                feat_norm = F.normalize(combined_feature, dim=-1)
                proto_bank = self.answer_prototypes / self.answer_prototypes.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                proto_logits = torch.matmul(feat_norm, proto_bank.t()) / self.qcas_proto_temp

                valid_proto_mask = (self.answer_proto_counts > 0).float().unsqueeze(0)  # [1, C]
                proto_logits = proto_logits * valid_proto_mask

                out_qa = out_qa + self.qcas_prior_weight * prior_logits + self.qcas_proto_weight * proto_logits

            if self.use_arc:
                reason_bank = self.answer_reasoning_prototypes / \
                              self.answer_reasoning_prototypes.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                reason_sim = torch.einsum('bkd,ckd->bck', reasoning_experts, reason_bank) / self.arc_temp
                reason_logits = torch.sum(reason_sim * reasoning_gates.unsqueeze(1), dim=-1)

                valid_reason_mask = (self.answer_reasoning_counts.sum(dim=-1) > 0).float().unsqueeze(0)  # [1, C]
                reason_logits = reason_logits * valid_reason_mask

                out_qa = out_qa + self.arc_weight * reason_logits

            outputs = ()

            if out_logits:
                outputs += (out_qa,)
            if out_features:
                if out_features_norm:
                    outputs += (F.normalize(combined_feature),)
                else:
                    outputs += (combined_feature,)
            if out_reasoning_features:
                outputs += (reasoning_experts, reasoning_gates,)
            if out_feature_before_fusion:
                outputs += (F.normalize(audio_feat_att), F.normalize(visual_feat_att),)
            if que_feature:
                outputs += (F.normalize(qst_feature),)
            if len(outputs) == 1:
                return outputs[0]
            else:
                return outputs

    @torch.no_grad()
    def update_answer_memory(self, features, labels, momentum=0.9):
        if self.modality != 'audio-visual':
            return
        if not getattr(self, 'use_qcas', False):
            return

        features = F.normalize(features.detach(), dim=-1)
        labels = labels.detach().long()

        unique_labels = labels.unique()
        for y in unique_labels:
            y_int = int(y.item())
            cls_feat = features[labels == y].mean(dim=0)

            if self.answer_proto_counts[y_int] == 0:
                self.answer_prototypes[y_int] = cls_feat
            else:
                self.answer_prototypes[y_int] = momentum * self.answer_prototypes[y_int] + (1.0 - momentum) * cls_feat
                self.answer_prototypes[y_int] = F.normalize(self.answer_prototypes[y_int], dim=0)

            self.answer_proto_counts[y_int] += (labels == y).sum().float()

    @torch.no_grad()
    def update_reasoning_memory(self, reasoning_experts, reasoning_gates, labels, momentum=0.9):
        if self.modality != 'audio-visual':
            return
        if not getattr(self, 'use_arc', False):
            return

        reasoning_experts = F.normalize(reasoning_experts.detach(), dim=-1)
        reasoning_gates = reasoning_gates.detach()
        labels = labels.detach().long()

        unique_labels = labels.unique()
        for y in unique_labels:
            y_int = int(y.item())
            cls_mask = (labels == y)
            cls_experts = reasoning_experts[cls_mask]   # [N, 4, 512]
            cls_gates = reasoning_gates[cls_mask]       # [N, 4]

            for k in range(self.num_reasoning_experts):
                gate_mass = cls_gates[:, k].sum()
                if gate_mass.item() <= 1e-6:
                    continue

                proto_k = (cls_experts[:, k] * cls_gates[:, k:k+1]).sum(dim=0) / gate_mass.clamp(min=1e-6)
                proto_k = F.normalize(proto_k, dim=0)

                if self.answer_reasoning_counts[y_int, k] == 0:
                    self.answer_reasoning_prototypes[y_int, k] = proto_k
                else:
                    self.answer_reasoning_prototypes[y_int, k] = \
                        momentum * self.answer_reasoning_prototypes[y_int, k] + (1.0 - momentum) * proto_k
                    self.answer_reasoning_prototypes[y_int, k] = \
                        F.normalize(self.answer_reasoning_prototypes[y_int, k], dim=0)

                self.answer_reasoning_counts[y_int, k] += gate_mass

    def incremental_classifier(self, num_ans):
        weight = self.classifier.weight.data
        bias = self.classifier.bias.data
        in_features = self.classifier.in_features
        out_features = self.classifier.out_features

        self.classifier = nn.Linear(in_features, num_ans, bias=True)
        self.classifier.weight.data[:out_features] = weight
        self.classifier.bias.data[:out_features] = bias
        nn.init.kaiming_uniform_(self.classifier.weight[out_features:])
        self.classifier.bias.data[out_features:].zero_()

        if self.modality == 'audio-visual':
            if getattr(self, 'use_qcas', False):
                prior_weight = self.answer_prior_head.weight.data
                prior_bias = self.answer_prior_head.bias.data

                self.answer_prior_head = nn.Linear(512, num_ans, bias=True)
                self.answer_prior_head.weight.data[:out_features] = prior_weight
                self.answer_prior_head.bias.data[:out_features] = prior_bias
                nn.init.kaiming_uniform_(self.answer_prior_head.weight.data[out_features:])
                self.answer_prior_head.bias.data[out_features:].zero_()

                old_proto = self.answer_prototypes
                old_counts = self.answer_proto_counts

                new_proto = old_proto.new_zeros((num_ans, old_proto.size(1)))
                new_proto[:out_features] = old_proto[:out_features]

                new_counts = old_counts.new_zeros(num_ans)
                new_counts[:out_features] = old_counts[:out_features]

                self._buffers['answer_prototypes'] = new_proto
                self._buffers['answer_proto_counts'] = new_counts

            if getattr(self, 'use_arc', False):
                old_reason_proto = self.answer_reasoning_prototypes
                old_reason_counts = self.answer_reasoning_counts

                new_reason_proto = old_reason_proto.new_zeros(
                    (num_ans, old_reason_proto.size(1), old_reason_proto.size(2))
                )
                new_reason_proto[:out_features] = old_reason_proto[:out_features]

                new_reason_counts = old_reason_counts.new_zeros(
                    (num_ans, old_reason_counts.size(1))
                )
                new_reason_counts[:out_features] = old_reason_counts[:out_features]

                self._buffers['answer_reasoning_prototypes'] = new_reason_proto
                self._buffers['answer_reasoning_counts'] = new_reason_counts




# Compatibility names for loading full-model checkpoints from the original code.
IncreAudioVisualNet = QARC
QstEncoder = QuestionEncoder
QBERLite = QBER
