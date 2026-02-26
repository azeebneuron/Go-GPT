package tokenizer

import (
	"fmt"
	"sort"
)

// Tokenizer maps characters to integer token IDs and back.
// It uses a simple character-level encoding with a special BOS (Beginning of Sequence) token.
type Tokenizer struct {
	Chars     []rune         // sorted unique characters
	CharToID  map[rune]int   // character -> token id
	IDToChar  map[int]rune   // token id -> character
	BOS       int            // special Beginning of Sequence token id
	VocabSize int            // total vocabulary size (chars + BOS)
}

// New builds a tokenizer from the given documents.
// It extracts all unique characters, sorts them, and assigns sequential IDs.
// The BOS token gets the ID after the last character.
func New(docs []string) *Tokenizer {
	// Collect unique characters
	charSet := make(map[rune]bool)
	for _, doc := range docs {
		for _, ch := range doc {
			charSet[ch] = true
		}
	}

	// Sort them for deterministic ordering
	chars := make([]rune, 0, len(charSet))
	for ch := range charSet {
		chars = append(chars, ch)
	}
	sort.Slice(chars, func(i, j int) bool { return chars[i] < chars[j] })

	// Build mappings
	charToID := make(map[rune]int, len(chars))
	idToChar := make(map[int]rune, len(chars))
	for i, ch := range chars {
		charToID[ch] = i
		idToChar[i] = ch
	}

	bos := len(chars)

	return &Tokenizer{
		Chars:     chars,
		CharToID:  charToID,
		IDToChar:  idToChar,
		BOS:       bos,
		VocabSize: len(chars) + 1,
	}
}

// Encode converts a string into a sequence of token IDs,
// surrounded by BOS tokens on both sides.
func (t *Tokenizer) Encode(s string) ([]int, error) {
	tokens := []int{t.BOS}
	for _, ch := range s {
		id, ok := t.CharToID[ch]
		if !ok {
			return nil, fmt.Errorf("unknown character: %c", ch)
		}
		tokens = append(tokens, id)
	}
	tokens = append(tokens, t.BOS)
	return tokens, nil
}

// Decode converts a token ID back to its character.
// Returns the character and true if valid, or 0 and false for BOS/unknown tokens.
func (t *Tokenizer) Decode(id int) (rune, bool) {
	if id == t.BOS {
		return 0, false
	}
	ch, ok := t.IDToChar[id]
	return ch, ok
}

// DecodeTokens converts a slice of token IDs back to a string,
// stopping at the first BOS token encountered.
func (t *Tokenizer) DecodeTokens(ids []int) string {
	var result []rune
	for _, id := range ids {
		ch, ok := t.Decode(id)
		if !ok {
			break
		}
		result = append(result, ch)
	}
	return string(result)
}
