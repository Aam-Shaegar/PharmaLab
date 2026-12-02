import { useResource } from "../../api/queries";
import type { Model, ModelRef, Page } from "../../api/types";

export function useModels() {
  return useResource<Page<Model>>("/models");
}
export const modelKey = (ref: ModelRef) => ref.model_id + "@" + ref.version;
