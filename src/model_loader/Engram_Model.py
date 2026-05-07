import torch
import numpy as np
from torch import nn
from dataclasses import dataclass
from config.Config import Config
def isprime(candidate):
    if candidate < 2:
        return False
    if candidate == 2:
        return True
    if candidate % 2 == 0:
        return False
    i = 3
    while i * i <= candidate:
        if candidate % i == 0:
            return False
        i += 2
    return True


def find_next_prime(start,seen_primes):
    candidate = start + 1
    while True:
        if isprime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1

class NgramHsahMapping:
    def __init__(
            self,
            engram_vocab_size,
            max_ngram_size,
            n_emed_per_ngram,
            n_head_per_ngram,
            layer_ids,
            seed=42
    ):
        self.pad_id = 0
        self.vocab_size_per_ngram = engram_vocab_size
        self.max_ngram_size = max_ngram_size
        self.n_emed_per_ngram = n_emed_per_ngram
        self.n_head_per_ngram = n_head_per_ngram
        self.layer_ids = layer_ids
        self.seed = seed
        max_long = np.iinfo(np.int64).max
        M_max = int(max_long // 1000) #1000 is tokenizer size,but we has no tokenizer
        half_bound = max(1,M_max // 2)
        PRIME_1 = 10007
        self.layer_multipliers = {}
        for layer_id in self.layer_ids:
            base_seed = int(seed + PRIME_1  * int(layer_id))
            g = np.random.default_rng(base_seed)
            r = g.integers(
                low=0,
                high=half_bound,
                size=(self.max_ngram_size,),
                dtype=np.int64
            )
            multipliers = r * 2 + 1
            self.layer_multipliers[layer_id] = multipliers
        self.vocab_size_across_layers = self.calculate_vocab_size_acress_layers()
    def calculate_vocab_size_acress_layers(self):
        seen_primes = set()
        vocab_size_across_layers = {}
        for layer_id in self.layer_ids:
            all_ngram_heads_sizes = []
            for ngram in range(2,self.max_ngram_size + 1):
                current_ngram_heads_sizes = []
                vocab_size = self.vocab_size_per_ngram[ngram - 2]
                num_haed = self.n_head_per_ngram
                current_prime_search_start = vocab_size - 1
                for _ in range(num_haed):
                    found_prime = find_next_prime(
                        current_prime_search_start,
                        seen_primes
                    )
                    seen_primes.add(found_prime)
                    current_ngram_heads_sizes.append(found_prime)
                    current_prime_search_start = found_prime
                all_ngram_heads_sizes.append(current_ngram_heads_sizes)
            vocab_size_across_layers[layer_id] = all_ngram_heads_sizes
        return vocab_size_across_layers
    def _get_ngram_hasheds(
        self,
        input_ids:np.ndarray,
        layer_id:int
    ):
        x = np.asarray(input_ids,dtype=np.int64)
        B,T = x.shape
        multipliers = self.layer_multipliers[layer_id]
        def shift_k(k:int)->np.ndarray:
            if k == 0 :return x
            shifted = np.pad(x,((0,0),(k,0)),mode='constant',constant_values=self.pad_id)[:,:T]
            return shifted
        base_shifts = [shift_k(k) for k in range(self.max_ngram_size)]
        all_hashes = []
        for n in range(2,self.max_ngram_size + 1):
            n_gram_index = n - 2
            tokens = base_shifts[:n]
            mix = (tokens[0] * multipliers[0])
            for k in range(1,n):
                mix = np.bitwise_xor(mix,tokens[k] * multipliers[k])
            num_heads_for_this_ngram = self.n_head_per_ngram
            head_vocab_sizes = self.vocab_size_across_layers[layer_id][n_gram_index]
            for j in range(num_heads_for_this_ngram):
                mod = int(head_vocab_sizes[j])
                head_hash = mix % mod
                all_hashes.append(head_hash.astype(np.int64,copy=False))
        return np.stack(all_hashes,axis=2)
    def hash(self,input_ids):
        hash_ids_for_all_layers = {}
        for layer_id in self.layer_ids:
            hash_ids_for_all_layers[layer_id] = self._get_ngram_hasheds(input_ids,layer_id)
        return hash_ids_for_all_layers
    
class MultHeadEmbedding(nn.Module):
    def __init__(self,list_of_N:list[int],D:int):
        super().__init__()
        self.num_heads = len(list_of_N)
        self.embedding_dim = D
        offsets = [0]
        for n in list_of_N[:-1]:
            offsets.append(offsets[-1] + n)
        self.register_buffer('offsets',torch.tensor(offsets,dtype=torch.long))
        total_N = sum(list_of_N)
        self.embedding = nn.Embedding(num_embeddings=total_N,embedding_dim=D)
    def forward(self,input_ids:torch.Tensor)->torch.Tensor:
        shifted_input_ids = input_ids + self.offsets
        output = self.embedding(shifted_input_ids)
        return output
@dataclass
class engram_cfg:
    def __init__(self):
        self.engram_vocab_size = 1000
        self.max_ngram_size = 5
        self.n_head_per_ngram = 2
        self.n_emb_per_ngram = 1000
        self.pad_id = 0
        self.mask_id = 1
        self.engram_hidden_size = 1024
        
        pass


class Engram(nn.Module):
    def __init__(self,layer_id):
        self.layer_id = layer_id
        self.engram_cfg = engram_cfg()
        self.hash_mapping = NgramHsahMapping(
            engram_vocab_size=self.engram_cfg.engram_vocab_size,
            max_ngram_size=self.engram_cfg.max_ngram_size,
            n_head_per_ngram=self.engram_cfg.n_head_per_ngram,
            vocab_size_per_ngram=self.engram_cfg.n_emb_per_ngram,
            pad_id=self.engram_cfg.pad_id,
            layer_ids=[layer_id]
        )
        self.multi_head_embedding = MultHeadEmbedding(
            list_of_N=[x for y in self.hash_mapping.vocab_size_across_layers[self.layer_id] for x in y],
            D = self.engram_cfg.n_emb_per_ngram // self.engram_cfg.n_head_per_ngram
        )
        self.short_conv = ShortConv(
            hidden_size = Config().student_hidden_dim,
            kernel_size = self.engram_cfg.kernel_size,
            dilation = self.engram_cfg.max_ngram_size,
            hc_mult = Config().hc_mult
        )
        engram_hidden_size = (self.engram_cfg.max_ngram_size-1) *self.engram_cfg.n_emb_per_ngram
        self.value_proj = nn.Linear(self.engram_cfg.engram_hidden_size)
        self.key_proj = nn.ModuleList(
            [nn.Linear(self.engram_cfg.engram_hidden_size,Config().student_hidden_dim) for _ in range(Config().hc_mult)]
        )
        self.norm1 = nn.ModuleList([nn.RMSNorm(Config().student_hidden_dim) for _ in range(Config().hc_mult)])
        self.norm2 = nn.ModuleList([nn.RMSNorm(Config().student_hidden_dim) for _ in range(Config().hc_mult)])
    def forward(self,hidden_states:torch.Tensor,input_ids:torch.Tensor)->torch.Tensor: 
        hash_input_ids = torch.from_numpy(self.hash_mapping.hash(input_ids)[self.layer_id])
        embeddings = self.multi_head_embedding(hash_input_ids).flatten(start_dim=-2)
        gates = []
        for hc_idx in range(Config().hc_mult):
            key = self.key_proj[hc_idx](embeddings)
            normed_key = self.norm1[hc_idx](key)
            query = hidden_states[:,:,hc_idx,:]
            normed_query = self.norm2[hc_idx](query)
            gate = (normed_key * normed_query).sum(dim=-1) / math.sqrt(Config().student_hidden_dim)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gate = gate.sigmoid().unsqueeze(-1)
            gates.append(gate)
        gates = torch.stark(gates,dim=-2)
        value = gates * self.value_proj(embeddings).unsqueeze(2)
        output = value + self.short_conv(value)
        return output