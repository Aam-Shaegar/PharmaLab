import { useEffect, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ApiError, setCsrfToken } from "../api/client";

export const client = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30_000,
      retry: (count, error) =>
        count < 1 && (!(error instanceof ApiError) || error.status >= 500),
      refetchOnWindowFocus: false,
    },
  },
});

export function Providers({ children }: { children: ReactNode }) {
  useEffect(() => {
    const clearSession = () => {
      setCsrfToken("");
      client.clear();
      client.setQueryData(["session"], null);
    };
    window.addEventListener("pharmalab:session-expired", clearSession);
    return () =>
      window.removeEventListener("pharmalab:session-expired", clearSession);
  }, []);
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}
