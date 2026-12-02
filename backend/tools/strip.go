package main

import (
	"go/format"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
)

func main() {
	for _, root := range os.Args[1:] {
		err := filepath.WalkDir(root, func(path string, entry os.DirEntry, err error) error {
			if err != nil || entry.IsDir() || filepath.Ext(path) != ".go" {
				return err
			}
			fset := token.NewFileSet()
			syntax, err := parser.ParseFile(fset, path, nil, 0)
			if err != nil {
				return err
			}
			file, err := os.Create(path)
			if err != nil {
				return err
			}
			err = format.Node(file, fset, syntax)
			closeErr := file.Close()
			if err != nil {
				return err
			}
			return closeErr
		})
		if err != nil {
			panic(err)
		}
	}
}
