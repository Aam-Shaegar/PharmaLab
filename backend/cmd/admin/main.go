package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/service"
	"log"
	"os"
	"strings"
	"time"
)

func main() {
	if len(os.Args) < 2 {
		log.Fatal("usage: admin create|password|disable -email EMAIL [-role researcher|admin]; supply password on stdin")
	}
	action := os.Args[1]
	f := flag.NewFlagSet(action, flag.ExitOnError)
	email := f.String("email", "", "account email")
	role := f.String("role", "researcher", "account role")
	f.Parse(os.Args[2:])
	var pw string
	if action != "disable" {
		s := bufio.NewScanner(os.Stdin)
		if !s.Scan() {
			log.Fatal("password required on stdin")
		}
		pw = strings.TrimSuffix(s.Text(), "\r")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	s, e := repository.Open(ctx, os.Getenv("DATABASE_URL"))
	if e != nil {
		log.Fatal("database unavailable")
	}
	defer s.Pool.Close()
	if e = service.Account(ctx, s, action, *email, pw, *role); e != nil {
		log.Fatal("account operation failed")
	}
	fmt.Println("Account updated")
}
