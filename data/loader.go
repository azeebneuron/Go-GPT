package data

import (
	"bufio"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"os"
	"strings"
)

const defaultURL = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt"

// LoadDocs loads a list of documents (one per line) from a text file.
// If the file doesn't exist, it downloads it from the default names dataset.
func LoadDocs(path string) ([]string, error) {
	if _, err := os.Stat(path); os.IsNotExist(err) {
		fmt.Printf("downloading dataset to %s...\n", path)
		if err := download(defaultURL, path); err != nil {
			return nil, fmt.Errorf("failed to download dataset: %w", err)
		}
	}

	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var docs []string
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line != "" {
			docs = append(docs, line)
		}
	}
	return docs, scanner.Err()
}

// ShuffleDocs shuffles the documents in place using the provided RNG.
func ShuffleDocs(docs []string, rng *rand.Rand) {
	rng.Shuffle(len(docs), func(i, j int) {
		docs[i], docs[j] = docs[j], docs[i]
	})
}

func download(url, path string) error {
	resp, err := http.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != 200 {
		return fmt.Errorf("HTTP %d", resp.StatusCode)
	}

	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	_, err = io.Copy(f, resp.Body)
	return err
}
