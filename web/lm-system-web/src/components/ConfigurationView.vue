<script setup lang="ts">
import ElementSelector from './ElementSelector.vue'
import ConfigurationCards from './ConfigurationCards.vue'
import ParameterSelector from './ParameterSelector.vue'
import ParameterizedElementSelector from './ParameterizedElementSelector.vue'
import { ref, watch, computed, onMounted, defineEmits } from 'vue'
import { available } from '../util'
import { server } from '../settings'
import type { Ref } from 'vue'
import type {
  Element,
  ModelConfiguration,
  TokenizerConfiguration,
  Parameter,
  LLMElements,
} from '../configurationTypes'

const emit = defineEmits([
  'newParameters',
  'newSelectedConfiguration',
  'newSelectedStrategy',
  'newSelectedSmoothing',
])

const llmElements: Ref<LLMElements> = ref({
  models: [],
  tokenizers: [],
  datasets: [],
  strategies: [],
  scoring: [],
  smoothing: [],
  model_configuration: [],
  tokenizer_configuration: [],
})
const parameters: Ref<Parameter[]> = ref([])

async function updateConfiguration() {
  console.log('updateConfiguration')
  if (!server) {
    console.error('Server URL is not defined.')
    return
  }
  const url = new URL('/config', server)
  console.debug('Fetching configuration from:', url.toString())
  let json
  try {
    const response = await fetch(url, {
      method: 'GET',
      headers: {
        'Content-Type': 'application/json',
      },
    })
    json = await response.json()
  } catch (error) {
    console.debug(Response.error())
  }

  llmElements.value.models = json.models || []
  llmElements.value.tokenizers = json.tokenizers || []
  llmElements.value.datasets = json.datasets || []
  llmElements.value.strategies = json.generation_options?.strategies || []
  llmElements.value.strategies = llmElements.value.strategies.map((strategy: Element) => {
    strategy.parameters = Array.isArray(strategy.parameters)
      ? strategy.parameters.map((param: Parameter) => {
          param.value = param.default
          return param
        })
      : []
    return strategy
  })
  llmElements.value.scoring = json.generation_options?.scoring || []
  llmElements.value.scoring = llmElements.value.scoring.map((scoring: Element) => {
    scoring.parameters = Array.isArray(scoring.parameters)
      ? scoring.parameters.map((param: Parameter) => {
          param.value = param.default
          return param
        })
      : []
    return scoring
  })
  llmElements.value.smoothing = json.generation_options?.smoothing || []
  llmElements.value.smoothing = llmElements.value.smoothing.map((smoothing: Element) => {
    smoothing.parameters = Array.isArray(smoothing.parameters)
      ? smoothing.parameters.map((param: Parameter) => {
          param.value = param.default
          return param
        })
      : []
    return smoothing
  })
  llmElements.value.model_configuration =
    json.configurations?.models.map((config: ModelConfiguration) => config) || []
  llmElements.value.tokenizer_configuration =
    json.configurations?.tokenizers.map((config: TokenizerConfiguration) => config) || []

  parameters.value = llmElements.value.scoring
    .flatMap((score: Element) => score.parameters)
    .concat(llmElements.value.strategies.flatMap((strategy: Element) => strategy.parameters))
    .concat(llmElements.value.smoothing.flatMap((smoothing: Element) => smoothing.parameters))
    .filter((param): param is Parameter => param !== undefined)

  emit('newParameters', parameters.value)
  console.debug(
    'Loaded configuration as:',
    ' \nModels: ',
    llmElements.value.models,
    ' \nTokenizers: ',
    llmElements.value.tokenizers,
    ' \nDatasets: ',
    llmElements.value.datasets,
    ' \nStrategies: ',
    llmElements.value.strategies,
    ' \nScoring: ',
    llmElements.value.scoring,
    ' \nSmoothing: ',
    llmElements.value.smoothing,
    ' \nModelConfiguration: ',
    llmElements.value.model_configuration,
  )
}

onMounted(() => {
  updateConfiguration()
})

const selectedModel = ref<string>('none')
const availableModels = computed(() => {
  return availableConfigurations.value.map((config) => config.model_type)
})

const selectedDataset = ref<string>('none')
const availableDatasets = computed(() => {
  return availableConfigurations.value.map((config) => config.dataset_name)
})

const selectedTokenizer = ref<string>('none')
const availableTokenizers = computed(() => {
  return availableConfigurations.value.map((config) => config.tokenizer_type)
})
const selectedStrategy = ref<string>('none')
const selectedSmoothing = ref<string>('none')

const selectedConfiguration = ref<string>('none') // TODO
const availableConfigurations = computed(() => {
  let _availableConfigurations: ModelConfiguration[] = llmElements.value.model_configuration
  if (selectedModel.value !== 'none') {
    _availableConfigurations = _availableConfigurations.filter((config) => {
      return config.model_type === selectedModel.value
    })
  }
  if (selectedTokenizer.value !== 'none') {
    _availableConfigurations = _availableConfigurations.filter((config) => {
      return config.tokenizer_type === selectedTokenizer.value
    })
  }
  if (selectedDataset.value !== 'none') {
    _availableConfigurations = _availableConfigurations.filter((config) => {
      return config.dataset_name === selectedDataset.value
    })
  }
  return _availableConfigurations
})

function updateParameters(parameter_name: string, value: number) {
  for (const param of parameters.value) {
    if (param.name === parameter_name) {
      param.value = value
    }
  }
}

function title(id: string, elementType: string = 'model'): string {
  let count: null | number = null
  if (elementType === 'model') {
    count = availableConfigurations.value.filter((config) => config.model_type === id).length
  } else if (elementType === 'tokenizer') {
    // Extract base tokenizer type from full tokenizer name (e.g., "whitespace-shakespeare-986" -> "whitespace")
    const baseTokenizerType = id.split('-')[0]
    count = availableConfigurations.value.filter((config) => {
      const configTokenizerType = config.tokenizer_type ? config.tokenizer_type.split('-')[0] : ''
      return configTokenizerType === baseTokenizerType
    }).length
  } else if (elementType === 'dataset') {
    count = availableConfigurations.value.filter((config) => config.dataset_name === id).length
  }
  let title = id.replace(/([-_])/g, ' ')
  if (count !== null) {
    title += ` (${count})`
  }
  return title
}

watch(parameters, async (newParameters, _) => {
  console.log('watch parameters: ', newParameters)
  emit('newParameters', newParameters)
})

watch(selectedConfiguration, async (newSelectedConfiguration, _) => {
  emit('newSelectedConfiguration', newSelectedConfiguration)
})

watch(selectedStrategy, async (newSelectedStrategy, _) => {
  emit('newSelectedStrategy', newSelectedStrategy)
})

watch(selectedSmoothing, async (newSelectedSmoothing, _) => {
  emit('newSelectedSmoothing', newSelectedSmoothing)
})
</script>

<template>
  <div
    class="uk-grid uk-grid-small uk-child-width-1-6@l uk-background-muted uk-padding-small"
    uk-grid
  >
    <div class="uk-child-width-expand">
      <h3>Models</h3>
      <ElementSelector
        v-for="model in llmElements.models"
        :title="title(model.name, 'model')"
        :id="model.name"
        :description="model.description || ''"
        :state="available(availableModels, selectedModel, model.name)"
        @selected="
          available(availableModels, selectedModel, model.name) === 'available'
            ? (selectedModel = model.name)
            : (selectedModel = selectedModel)
        "
        @deselect="selectedModel = 'none'"
      />
    </div>
    <div class="uk-child-width-expand">
      <h3>Datasets</h3>
      <ElementSelector
        v-for="dataset in llmElements.datasets"
        :title="title(dataset.name, 'dataset')"
        :id="dataset.name"
        :description="dataset.description || ''"
        :state="available(availableDatasets, selectedDataset, dataset.name)"
        @selected="
          available(availableDatasets, selectedDataset, dataset.name) === 'available'
            ? (selectedDataset = dataset.name)
            : (selectedDataset = selectedDataset)
        "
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
        @selected="
          available(availableTokenizers, selectedTokenizer, tokenizer.name) === 'available'
            ? (selectedTokenizer = tokenizer.name)
            : (selectedTokenizer = selectedTokenizer)
        "
        @deselect="selectedTokenizer = 'none'"
      />
    </div>
    <div class="uk-child-width-expand">
      <h3>Decoding Strategies</h3>
      <ParameterizedElementSelector
        v-for="strategy in llmElements.strategies"
        :title="title(strategy.name, 'strategy')"
        :id="strategy.name"
        :description="strategy.description"
        :state="selectedStrategy === strategy.name ? 'selected' : 'available'"
        :parameters="strategy.parameters || []"
        @changed="
          (parameter_name: string, value: number) => updateParameters(parameter_name, value)
        "
        @selected="selectedStrategy = strategy.name"
      />
    </div>
    <div class="uk-child-width-expand">
      <h3>Smoothing</h3>
      <ParameterizedElementSelector
        v-for="smoothing in llmElements.smoothing"
        :title="title(smoothing.name, 'smoothing')"
        :id="smoothing.name"
        :description="smoothing.description"
        :state="selectedSmoothing === smoothing.name ? 'selected' : 'available'"
        :parameters="smoothing.parameters || []"
        @changed="
          (parameter_name: string, value: number) => updateParameters(parameter_name, value)
        "
        @selected="selectedSmoothing = smoothing.name"
      />
    </div>
    <div class="uk-child-width-expand">
      <h3>Scoring</h3>
      <ParameterSelector
        v-for="score in llmElements.scoring"
        :title="title(score.name, 'scoring')"
        :id="score.name"
        :description="score.description"
        :parameters="score.parameters || []"
        @changed="
          (parameter_name: string, value: number) => updateParameters(parameter_name, value)
        "
      />
    </div>
  </div>

  <!-- Second Row -->
  <div class="uk-grid uk-grid-small uk-padding-small uk-child-width-1-4@s uk-grid-match" uk-grid>
    <ConfigurationCards
      v-for="config in availableConfigurations"
      :configuration="config"
      :state="selectedConfiguration === config.name ? 'selected' : 'available'"
      @selected="selectedConfiguration = config.name"
    />
  </div>
</template>
