<script setup lang="ts">
import { computed, ref } from 'vue'
import { formatTooltip, getStepSize } from '../util'
import type { Parameter } from '../configurationTypes'

const emit = defineEmits(['selected', 'changed'])
const props = defineProps<{
  state: string
  title: string
  id: string
  description: string
  parameters: Parameter[]
}>()

const buttonStyle = computed(() => ({
  'button-selected': props.state === 'selected',
  'button-available': props.state === 'available',
}))

const tooltip = computed(() => {
  return formatTooltip(props.description)
})

function clicked() {
  if (props.state === 'available') {
    emit('selected', props.id)
  }
}

function changed(parameter_name: string, value: number | undefined) {
  emit('changed', parameter_name, value)
}
</script>

<template>
  <div class="uk-margin-small">
    <button
      class="uk-button uk-button-default uk-width-1-1"
      :id="props.id"
      @click="clicked"
      :uk-tooltip="tooltip"
      :class="buttonStyle"
    >
      {{ title }}
    </button>
    <div v-if="state === 'selected'" v-for="parameter in props.parameters">
      <label class="uk-form-label" :for="parameter.name"
        >{{ parameter.name }}: {{ parameter.value }}</label
      >
      <input
        :id="parameter.name"
        class="uk-range"
        type="range"
        v-model="parameter.value"
        :min="parameter.min"
        :max="parameter.max"
        :step="getStepSize(parameter)"
        @change="changed(parameter.name, parameter.value)"
      />
    </div>
  </div>
</template>

<style lang="css" scoped>
.button-available {
  background-color: white;
  color: black;
}
.button-available:hover {
  background-color: var(--webis-blue-a1);
}
.button-selected {
  background-color: var(--webis-blue-tl1);
  color: white;
}
.button-selected:hover {
  background-color: var(--webis-blue-tl2);
}
</style>
