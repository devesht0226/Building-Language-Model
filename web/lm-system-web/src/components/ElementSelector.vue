<script setup lang="ts">
import { computed, ref } from 'vue'
import { formatTooltip } from '../util'

const emit = defineEmits(['selected', 'deselect'])
const props = defineProps<{
  state: string
  title: string
  id: string
  description: string
}>()

const buttonStyle = computed(() => ({
  'button-selected': props.state === 'selected',
  'uk-button-disabled': props.state === 'unavailable',
  'button-available': props.state === 'available',
}))

const tooltip = computed(() => {
  return formatTooltip(props.description)
})

function clicked() {
  if (props.state === 'available') {
    emit('selected', props.id)
  } else if (props.state === 'selected') {
    emit('deselect')
  }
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
  background-color: var(--webis-red-tl2);
}
</style>
