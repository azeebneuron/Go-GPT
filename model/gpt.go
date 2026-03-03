package model

import (
	"math"

	"github.com/azeebneuron/Go-GPT/autograd"
)

// KVCache stores the key and value vectors for each layer across positions.
// This allows efficient autoregressive generation without recomputing past states.
type KVCache struct {
	Keys   [][]*autograd.Value // [n_layer][position] each entry is [n_embd]
	Values [][]*autograd.Value
	keyBuf [][][]*autograd.Value // [n_layer][position][n_embd]
	valBuf [][][]*autograd.Value
}

// NewKVCache creates an empty KV cache for the given number of layers.
func NewKVCache(nLayer int) *KVCache {
	return &KVCache{
		keyBuf: make([][][]*autograd.Value, nLayer),
		valBuf: make([][][]*autograd.Value, nLayer),
	}
}

// Forward runs one step of the GPT model.
// Given a token ID and position, it returns logits over the vocabulary.
// The KV cache is updated in-place for autoregressive decoding.
func Forward(tokenID, posID int, sd *StateDict, cfg Config, kv *KVCache) []*autograd.Value {
	// Token + position embedding
	tokEmb := sd.WTE[tokenID]
	posEmb := sd.WPE[posID]
	x := VecAdd(tokEmb, posEmb)
	x = RMSNorm(x) // pre-norm before first layer

	for li := 0; li < cfg.NLayer; li++ {
		layer := sd.Layers[li]

		// === Multi-Head Self-Attention ===
		xResidual := x
		x = RMSNorm(x)

		q := Linear(x, layer.AttnWQ)
		k := Linear(x, layer.AttnWK)
		v := Linear(x, layer.AttnWV)

		// Append to KV cache
		kv.keyBuf[li] = append(kv.keyBuf[li], k)
		kv.valBuf[li] = append(kv.valBuf[li], v)

		// Multi-head attention
		xAttn := make([]*autograd.Value, 0, cfg.NEmbd)
		for h := 0; h < cfg.NHead; h++ {
			hs := h * cfg.HeadDim
			he := hs + cfg.HeadDim

			// Extract query head
			qH := q[hs:he]

			// Compute attention scores against all cached keys
			nPos := len(kv.keyBuf[li])
			attnLogits := make([]*autograd.Value, nPos)
			for t := 0; t < nPos; t++ {
				kH := kv.keyBuf[li][t][hs:he]
				dot := autograd.NewValue(0)
				for j := 0; j < cfg.HeadDim; j++ {
					dot = dot.Add(qH[j].Mul(kH[j]))
				}
				attnLogits[t] = dot.ScalarMul(1.0 / math.Sqrt(float64(cfg.HeadDim)))
			}

			attnWeights := Softmax(attnLogits)

			// Weighted sum of values
			headOut := make([]*autograd.Value, cfg.HeadDim)
			for j := 0; j < cfg.HeadDim; j++ {
				sum := autograd.NewValue(0)
				for t := 0; t < nPos; t++ {
					vH := kv.valBuf[li][t][hs:he]
					sum = sum.Add(attnWeights[t].Mul(vH[j]))
				}
				headOut[j] = sum
			}
			xAttn = append(xAttn, headOut...)
		}

		x = Linear(xAttn, layer.AttnWO)
		x = VecAdd(x, xResidual) // residual connection

		// === MLP Block ===
		xResidual = x
		x = RMSNorm(x)
		x = Linear(x, layer.MLPFC1)
		x = ReLUVec(x)
		x = Linear(x, layer.MLPFC2)
		x = VecAdd(x, xResidual) // residual connection
	}

	// Project to vocabulary
	logits := Linear(x, sd.LMHead)
	return logits
}
