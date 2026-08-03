package middleware

import (
	"errors"
	"io"
)

type limitedReadCloser struct {
	rc        io.ReadCloser
	remaining int64
}

func NewLimitedReader(rc io.ReadCloser, maxBytes int64) io.ReadCloser {
	return &limitedReadCloser{rc: rc, remaining: maxBytes}
}

func (l *limitedReadCloser) Read(p []byte) (int, error) {
	if l.remaining <= 0 {
		return 0, errors.New("request body too large")
	}
	if int64(len(p)) > l.remaining {
		p = p[:l.remaining]
	}
	n, err := l.rc.Read(p)
	l.remaining -= int64(n)
	return n, err
}

func (l *limitedReadCloser) Close() error {
	return l.rc.Close()
}
