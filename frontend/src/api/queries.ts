import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { queryString, request } from "./client";
import type { Page } from "./types";

export function useResource<T>(path: string, enabled = true) {
  return useQuery({
    queryKey: [path],
    enabled,
    queryFn: ({ signal }) => request<T>(path, { signal }),
  });
}

export function usePages<T>(
  path: string,
  filters: Record<string, string | number | undefined> = {},
  enabled = true,
) {
  return useInfiniteQuery({
    queryKey: [path, filters],
    enabled,
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam, signal }) =>
      request<Page<T>>(
        path + queryString({ limit: 30, ...filters, cursor: pageParam }),
        { signal },
      ),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
  });
}
