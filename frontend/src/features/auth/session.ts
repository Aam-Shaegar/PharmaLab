import { useQuery } from "@tanstack/react-query";
import { ApiError, request, setCsrfToken } from "../../api/client";
import type { Session } from "../../api/types";

export function useSession() {
  return useQuery({
    queryKey: ["session"],
    staleTime: Infinity,
    queryFn: async () => {
      try {
        const session = await request<Session>("/auth/me");
        setCsrfToken(session.csrf_token);
        return session;
      } catch (error) {
        if (error instanceof ApiError && error.status === 401) return null;
        throw error;
      }
    },
  });
}
