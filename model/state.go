package model

import (
	"math/rand"

	"github.com/azeebneuron/Go-GPT/autograd"
)

// Config holds the hyperparameters for the GPT model.
type Config struct {
	VocabSize int
	NLayer    int
	NEmbd     int
	BlockSize int
	NHead     int
	HeadDim   int // derived: NEmbd / NHead
}

// DefaultConfig returns a minimal config suitable for character-level generation.
func DefaultConfig(vocabSize int) Config {
	nEmbd := 16
	nHead := 4
	return Config{
		VocabSize: vocabSize,
		NLayer:    1,
		NEmbd:     nEmbd,
		BlockSize: 16,
		NHead:     nHead,
		HeadDim:   nEmbd / nHead,
	}
}

// StateDict holds all learnable parameters of the model.
type StateDict struct {
	WTE    [][]*autograd.Value // token embeddings [vocab_size][n_embd]
	WPE    [][]*autograd.Value // position embeddings [block_size][n_embd]
	LMHead [][]*autograd.Value // output projection [vocab_size][n_embd]
	Layers []LayerParams
}

// LayerParams holds the parameters for a single transformer layer.
type LayerParams struct {
	AttnWQ [][]*autograd.Value // query projection [n_embd][n_embd]
	AttnWK [][]*autograd.Value // key projection [n_embd][n_embd]
	AttnWV [][]*autograd.Value // value projection [n_embd][n_embd]
	AttnWO [][]*autograd.Value // output projection [n_embd][n_embd]
	MLPFC1 [][]*autograd.Value // first MLP layer [4*n_embd][n_embd]
	MLPFC2 [][]*autograd.Value // second MLP layer [n_embd][4*n_embd]
}

// randMatrix creates a matrix of Values with Gaussian initialization.
func randMatrix(rng *rand.Rand, nout, nin int, std float64) [][]*autograd.Value {
	mat := make([][]*autograd.Value, nout)
	for i := range mat {
		mat[i] = make([]*autograd.Value, nin)
		for j := range mat[i] {
			mat[i][j] = autograd.NewValue(rng.NormFloat64() * std)
		}
	}
	return mat
}

// NewStateDict initializes all model parameters with small random values.
func NewStateDict(cfg Config, rng *rand.Rand) *StateDict {
	std := 0.08

	sd := &StateDict{
		WTE:    randMatrix(rng, cfg.VocabSize, cfg.NEmbd, std),
		WPE:    randMatrix(rng, cfg.BlockSize, cfg.NEmbd, std),
		LMHead: randMatrix(rng, cfg.VocabSize, cfg.NEmbd, std),
		Layers: make([]LayerParams, cfg.NLayer),
	}

	for i := range sd.Layers {
		sd.Layers[i] = LayerParams{
			AttnWQ: randMatrix(rng, cfg.NEmbd, cfg.NEmbd, std),
			AttnWK: randMatrix(rng, cfg.NEmbd, cfg.NEmbd, std),
			AttnWV: randMatrix(rng, cfg.NEmbd, cfg.NEmbd, std),
			AttnWO: randMatrix(rng, cfg.NEmbd, cfg.NEmbd, std),
			MLPFC1: randMatrix(rng, 4*cfg.NEmbd, cfg.NEmbd, std),
			MLPFC2: randMatrix(rng, cfg.NEmbd, 4*cfg.NEmbd, std),
		}
	}

	return sd
}

// Params returns a flat slice of all learnable parameters.
func (sd *StateDict) Params() []*autograd.Value {
	var params []*autograd.Value

	appendMatrix := func(m [][]*autograd.Value) {
		for _, row := range m {
			params = append(params, row...)
		}
	}

	appendMatrix(sd.WTE)
	appendMatrix(sd.WPE)
	appendMatrix(sd.LMHead)

	for _, layer := range sd.Layers {
		appendMatrix(layer.AttnWQ)
		appendMatrix(layer.AttnWK)
		appendMatrix(layer.AttnWV)
		appendMatrix(layer.AttnWO)
		appendMatrix(layer.MLPFC1)
		appendMatrix(layer.MLPFC2)
	}

	return params
}
