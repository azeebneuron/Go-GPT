package tokenizer

import "testing"

func TestTokenizerBasic(t *testing.T) {
	docs := []string{"abc", "bcd"}
	tok := New(docs)

	if tok.VocabSize != 5 { // a, b, c, d + BOS
		t.Errorf("expected vocab size 5, got %d", tok.VocabSize)
	}

	if tok.BOS != 4 {
		t.Errorf("expected BOS=4, got %d", tok.BOS)
	}
}

func TestEncodeDecode(t *testing.T) {
	docs := []string{"hello", "world"}
	tok := New(docs)

	tokens, err := tok.Encode("hello")
	if err != nil {
		t.Fatalf("encode failed: %v", err)
	}

	// Should start and end with BOS
	if tokens[0] != tok.BOS {
		t.Error("expected BOS at start")
	}
	if tokens[len(tokens)-1] != tok.BOS {
		t.Error("expected BOS at end")
	}

	// Decode back (skip BOS tokens)
	decoded := tok.DecodeTokens(tokens[1:])
	if decoded != "hello" {
		t.Errorf("round-trip failed: expected 'hello', got '%s'", decoded)
	}
}

func TestUnknownChar(t *testing.T) {
	docs := []string{"abc"}
	tok := New(docs)

	_, err := tok.Encode("xyz")
	if err == nil {
		t.Error("expected error for unknown characters")
	}
}

func TestDeterministicOrder(t *testing.T) {
	docs := []string{"zba"}
	tok := New(docs)

	// Characters should be sorted: a=0, b=1, z=2
	if tok.CharToID['a'] != 0 || tok.CharToID['b'] != 1 || tok.CharToID['z'] != 2 {
		t.Errorf("expected sorted order a=0,b=1,z=2, got a=%d,b=%d,z=%d",
			tok.CharToID['a'], tok.CharToID['b'], tok.CharToID['z'])
	}
}
