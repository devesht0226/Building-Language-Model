<script setup lang="ts">
import ElementSelector from './ElementSelector.vue';
import ConfigurationCards from './ConfigurationCards.vue';
import ScoringSelector from './ScoringSelector.vue';
import { ref, watch, computed, onBeforeMount, onMounted, defineEmits } from 'vue'
import { available } from '../util'
import type { Ref } from 'vue'
import type { Element, ModelConfiguration, TokenizerConfiguration, Parameter, LLMElements } from '../configurationTypes';

const props = defineProps<{
  server: string,
}>()

const emit = defineEmits(['newParameters', 'newSelectedConfiguration'])

const llmElements: Ref<LLMElements> = ref({
  models: [],
  tokenizers: [],
  datasets: [],
  strategies: [],
  scoring: [],
  model_configuration: [],
  tokenizer_configuration: [],
});
const parameters: Ref<Parameter[]> = ref([])

async function updateConfiguration() {
  console.log("updateConfiguration");
  if (!props.server) {
    console.error("Server URL is not defined.");
    return;
  }
  const url = new URL("/config", props.server);
  console.debug("Fetching configuration from:", url.toString());
  const response = await fetch(url, {
    method: "GET",
  });
  const json = await response.json();

  llmElements.value.models = json.models.map((model: Element) => model) || [];
  llmElements.value.tokenizers = json.tokenizers.map((tokenizer: Element) => tokenizer) || [];
  llmElements.value.datasets = json.datasets.map((dataset: Element) => dataset) || [];
  llmElements.value.strategies = json.generation_options?.strategies.map((strategy: Element) => strategy) || [];
  llmElements.value.scoring = json.generation_options?.scoring.map((score: Element) => score) || [];
  llmElements.value.model_configuration = json.configurations?.models.map((config: ModelConfiguration) => config) || [];
  llmElements.value.tokenizer_configuration = json.configurations?.tokenizers.map((config: TokenizerConfiguration) => config) || [];
  // TODO remove elements that are never used in a configuration -> on server ?
  parameters.value = json.generation_options?.scoring.flatMap((score: Element) => score.parameters) || [];
  parameters.value = parameters.value.map((param: Parameter) => {
    param.value = param.default
    return param
  })
  emit("newParameters", parameters.value)
  console.debug(
    llmElements.value.models, 
    llmElements.value.tokenizers, 
    llmElements.value.datasets, 
    llmElements.value.strategies, 
    llmElements.value.scoring, 
    llmElements.value.model_configuration, 
    llmElements.value.tokenizer_configuration);
};

onBeforeMount(() => {
  updateConfiguration();
});

const selectedModel = ref<string>('none');
const availableModels = computed(() => {
  return availableConfigurations.value.map(config => config.model_type);
});

const selectedDataset = ref<string>('none');
const availableDatasets = computed(() => {
  return availableConfigurations.value.map(config => config.dataset_name);
});

const selectedTokenizer = ref<string>('none');
const availableTokenizers = computed(() => {
  return availableConfigurations.value.map(config => config.tokenizer_type);
});
const selectedStrategy = ref<string>('none');

const selectedConfiguration = ref<string>('none'); // TODO 
const availableConfigurations = computed(() => {
  var _availableConfigurations: ModelConfiguration[] = llmElements.value.model_configuration;
  if (selectedModel.value !== 'none') {
    _availableConfigurations = _availableConfigurations.filter(config => {
      return config.model_type === selectedModel.value;
    });
  }
  if (selectedTokenizer.value !== 'none') {
    _availableConfigurations = _availableConfigurations.filter(config => {
      return config.tokenizer_type === selectedTokenizer.value;
    });
  }
  if (selectedDataset.value !== 'none') {
    _availableConfigurations = _availableConfigurations.filter(config => {
      return config.dataset_name === selectedDataset.value;
    });
  }
  return _availableConfigurations;
});

function updateParameters(parameter_name: string, value: number) {
  for (const param of parameters.value) {
    if (param.name === parameter_name) {
      param.value = value;
    }
  }
}

function title(id: string, elementType: string = 'model'): string {
  var count: null | number = null;
  if (elementType === 'model') {
    count = availableConfigurations.value.filter(config => config.model_type === id).length;
  } else if (elementType === 'tokenizer') {
    count = availableConfigurations.value.filter(config => config.tokenizer_type === id).length;
  } else if (elementType === 'dataset') {
    count = availableConfigurations.value.filter(config => config.dataset_name === id).length;
  }
  var title = id.replace(/([-_])/g, ' ')
  if (count !== null) {
    title += ` (${count})`
  }
  return title
}

watch(parameters, async (newParameters, oldParameters) => {
  console.log("watch parameters: ", newParameters)
  emit("newParameters", newParameters)

})

watch(selectedConfiguration, async (newSelectedConfiguration, oldSelectedConfiguration) => {
  emit("newSelectedConfiguration", newSelectedConfiguration)
})

</script>

<template>
  <div class="uk-grid uk-grid-small uk-child-width-1-5@l uk-background-muted uk-padding-small" uk-grid>
    <div class="uk-child-width-expand">
      <h3>Models</h3>
      <ElementSelector
        v-for="model in llmElements.models"
        :title="title(model.name, 'model')"
        :id="model.name"
        :description="model.description"
        :state="available(availableModels, selectedModel, model.name)"
        @selected="available(availableModels, selectedModel, model.name)==='available'?selectedModel = model.name:selectedModel = selectedModel"
        @deselect="selectedModel = 'none'"
      />
    </div>
    <div class="uk-child-width-expand">
      <h3>Datasets</h3>
      <ElementSelector
        v-for="dataset in llmElements.datasets"
        :title="title(dataset.name, 'dataset')"
        :id="dataset.name"
        :description="dataset.description"
        :state="available(availableDatasets, selectedDataset, dataset.name)"
        @selected="available(availableDatasets, selectedDataset, dataset.name)==='available'?selectedDataset = dataset.name:selectedDataset = selectedDataset"
        @deselect="selectedDataset = 'none'"
      />
    </div>
    <div class="uk-child-width-expand">
      <h3>Tokenizers</h3>
      <ElementSelector
        v-for="tokenizer in llmElements.tokenizers"
        :title="title(tokenizer.name, 'tokenizer')"
        :id="tokenizer.name"
        :description="tokenizer.description"
        :state="available(availableTokenizers, selectedTokenizer, tokenizer.name)"
        @selected="available(availableTokenizers, selectedTokenizer, tokenizer.name)==='available'?selectedTokenizer = tokenizer.name:selectedTokenizer = selectedTokenizer"
        @deselect="selectedTokenizer = 'none'"
      />
    </div>
    <div class="uk-child-width-expand">
      <h3>Decoding Strategies</h3>
      <ElementSelector
        v-for="strategy in llmElements.strategies"
        :title="title(strategy.name, 'strategy')"
        :id="strategy.name"
        :description="strategy.description"
        :state="selectedStrategy === strategy.name ? 'selected' : 'available'"
        @selected="selectedStrategy = strategy.name;"
        @deselect="selectedStrategy = 'none'"
      />
    </div>
    <div class="uk-child-width-expand">
      <h3>TODO: Scoring</h3>
      <ScoringSelector
        v-for="score in llmElements.scoring"
        :title="title(score.name, 'scoring')"
        :id="score.name"
        :description="score.description"
        :parameters="score.parameters"
        @changed="(parameter_name: string, value: number) => updateParameters(parameter_name, value)"
      />
    </div>
  </div>
  
  <!-- Second Row -->
  <div class="uk-grid uk-grid-small uk-padding-small uk-child-width-1-4@s uk-grid-match" uk-grid>
    <ConfigurationCards
      v-for="config in availableConfigurations"
      :configuration="config"
      :state="selectedConfiguration === config.name ? 'selected' : 'available'"
      @selected="selectedConfiguration = config.name;"
    />    
  </div>
</template>
