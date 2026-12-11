//go:build !linux && !darwin

package main

import (
	"errors"
	"os"
)

func lockProfile(string) (*os.File, error) {
	return nil, errors.New("managed profiles require Linux or macOS")
}
