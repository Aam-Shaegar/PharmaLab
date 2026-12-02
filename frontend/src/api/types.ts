import type { components } from "./generated";

type Schemas = components["schemas"];

export type Session = Schemas["Session"];
export type Project = Schemas["Project"];
export type Model = Schemas["Model"];
export type ModelRef = Schemas["ModelRef"];
export type Prediction = Schemas["Prediction"];
export type PredictInput = Schemas["PredictInput"];
export type Inspection = Schemas["Inspection"];
export type Similarity = Schemas["Similarity"];
export type Explanation = Schemas["Explanation"];
export type Molecule = Schemas["Molecule"];
export type Job = Schemas["Job"];
export type JobResult = Schemas["JobResult"];
export type Property = Schemas["Property"];

export type Page<T> = { items: T[]; next_cursor: string | null };
export type Overview = Schemas["Overview"];
export type Benchmarks = Schemas["Benchmarks"];
export type Datasets = Schemas["Datasets"];
