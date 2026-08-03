// Package store persists saved bills as a JSON file on a Docker volume.
// Right-sized for a personal/small-team reimbursement tool: one process,
// mutex-guarded, atomic writes (temp file + rename) so a crash mid-write
// can never corrupt existing data.
package store

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"sync"

	"github.com/docextract-api/internal/model"
)

type BillStore struct {
	mu   sync.Mutex
	path string
}

func New(dataDir string) (*BillStore, error) {
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return nil, fmt.Errorf("cannot create data dir: %w", err)
	}
	return &BillStore{path: filepath.Join(dataDir, "bills.json")}, nil
}

func (s *BillStore) load() ([]model.Bill, error) {
	data, err := os.ReadFile(s.path)
	if os.IsNotExist(err) {
		return []model.Bill{}, nil
	}
	if err != nil {
		return nil, err
	}
	var bills []model.Bill
	if err := json.Unmarshal(data, &bills); err != nil {
		return nil, fmt.Errorf("bills file corrupted: %w", err)
	}
	return bills, nil
}

func (s *BillStore) save(bills []model.Bill) error {
	data, err := json.MarshalIndent(bills, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}

func (s *BillStore) List() ([]model.Bill, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	bills, err := s.load()
	if err != nil {
		return nil, err
	}
	// newest first
	sort.Slice(bills, func(i, j int) bool {
		return bills[i].CreatedAt.After(bills[j].CreatedAt)
	})
	return bills, nil
}

func (s *BillStore) Add(bill model.Bill) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	bills, err := s.load()
	if err != nil {
		return err
	}
	bills = append(bills, bill)
	return s.save(bills)
}

func (s *BillStore) Delete(id string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	bills, err := s.load()
	if err != nil {
		return false, err
	}
	kept := bills[:0]
	found := false
	for _, b := range bills {
		if b.ID == id {
			found = true
			continue
		}
		kept = append(kept, b)
	}
	if !found {
		return false, nil
	}
	return true, s.save(kept)
}
