export interface Parameter {
  name: string;
  default: number;
  min: number;
  max: number;
  value?: number;
  dtype?: string;
}

export interface Element {
  name: string;
  description: string;
  parameters?: Parameter[]
}

export interface ModelConfiguration {
  name: string;
  dataset_name: string;
  model_type: string;
  tokenizer_type: string;
  trained_model_name: string;
  trained_tokenizer_name: string;
  dropout?: number;
  embedding_dim?: number;
  hidden_dim?: number;
  learning_rate?: number;
  num_layers?: number;
  rnn_type?: string;
  seq_length?: number;
  vocab_size?: number;
  n?: number;
  smoothing_method?: string;
}

export interface TokenizerConfiguration {
  name: string;
  trained_tok_name: string,
  tokenizer_name: string,
  dataset_name: string,
  max_size: number,
}

export interface LLMElements {
  models: Element[]
  tokenizers: Element[]
  datasets: Element[]
  strategies: Element[]
  scoring: Element[]
  model_configuration: ModelConfiguration[]
  tokenizer_configuration: TokenizerConfiguration[]
}