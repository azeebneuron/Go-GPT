package main

import (
	"fmt"
	"log"
	"math/rand"

	"github.com/azeebneuron/Go-GPT/autograd"
	"github.com/azeebneuron/Go-GPT/data"
	"github.com/azeebneuron/Go-GPT/model"
	"github.com/azeebneuron/Go-GPT/tokenizer"
	"github.com/azeebneuron/Go-GPT/training"
)

func main() {
	rng := rand.New(rand.NewSource(42))

	// Load dataset
	docs, err := data.LoadDocs("input.txt")
	if err != nil {
		log.Fatal(err)
	}
	data.ShuffleDocs(docs, rng)
	fmt.Printf("num docs: %d\n", len(docs))

	// Build tokenizer
	tok := tokenizer.New(docs)
	fmt.Printf("vocab size: %d\n", tok.VocabSize)

	// Initialize model
	cfg := model.DefaultConfig(tok.VocabSize)
	sd := model.NewStateDict(cfg, rng)
	params := sd.Params()
	fmt.Printf("num params: %d\n", len(params))

	// Create optimizer
	adamCfg := training.DefaultAdamConfig()
	optimizer := training.NewAdam(params, adamCfg)

	// Training loop
	numSteps := 1000
	for step := 0; step < numSteps; step++ {
		doc := docs[step%len(docs)]
		tokens, err := tok.Encode(doc)
		if err != nil {
			log.Fatalf("tokenize error: %v", err)
		}

		n := len(tokens) - 1
		if n > cfg.BlockSize {
			n = cfg.BlockSize
		}

		// Forward pass: process each position, accumulate loss
		kv := model.NewKVCache(cfg.NLayer)
		losses := make([]*autograd.Value, 0, n)

		for pos := 0; pos < n; pos++ {
			tokenID := tokens[pos]
			targetID := tokens[pos+1]

			logits := model.Forward(tokenID, pos, sd, cfg, kv)
			probs := model.Softmax(logits)

			// Cross-entropy loss for this position
			lossT := probs[targetID].Log().ScalarMul(-1)
			losses = append(losses, lossT)
		}

		// Average loss over the sequence
		loss := autograd.NewValue(0)
		for _, l := range losses {
			loss = loss.Add(l)
		}
		loss = loss.ScalarMul(1.0 / float64(n))

		// Backward pass
		loss.Backward()

		// Optimizer step
		optimizer.Step(step, numSteps)

		if (step+1)%100 == 0 || step == 0 {
			fmt.Printf("step %4d / %4d | loss %.4f\n", step+1, numSteps, loss.Data)
		}
	}

	// Inference: generate new names
	fmt.Println("\n--- inference (new, hallucinated names) ---")
	temperature := 0.5

	for i := 0; i < 20; i++ {
		kv := model.NewKVCache(cfg.NLayer)
		tokenID := tok.BOS
		var sample []int

		for pos := 0; pos < cfg.BlockSize; pos++ {
			logits := model.Forward(tokenID, pos, sd, cfg, kv)

			// Apply temperature
			scaled := make([]*autograd.Value, len(logits))
			for j, l := range logits {
				scaled[j] = l.ScalarMul(1.0 / temperature)
			}
			probs := model.Softmax(scaled)

			// Sample from distribution
			weights := make([]float64, len(probs))
			for j, p := range probs {
				weights[j] = p.Data
			}
			tokenID = weightedSample(rng, weights)

			if tokenID == tok.BOS {
				break
			}
			sample = append(sample, tokenID)
		}

		name := tok.DecodeTokens(sample)
		fmt.Printf("sample %2d: %s\n", i+1, name)
	}
}

// weightedSample picks an index from weights with probability proportional to the weight.
func weightedSample(rng *rand.Rand, weights []float64) int {
	total := 0.0
	for _, w := range weights {
		total += w
	}
	r := rng.Float64() * total
	cumulative := 0.0
	for i, w := range weights {
		cumulative += w
		if r <= cumulative {
			return i
		}
	}
	return len(weights) - 1
}
