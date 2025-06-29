<script setup lang="ts">
import { computed, ref } from 'vue';
import type { Parameter } from '../configurationTypes';

const emit = defineEmits(['changed'])
const props = defineProps<{
  title: string
  id: string
  description: string
  parameters: Parameter[]
}>();

const value = ref(0)

const tooltip = computed(() => {
    // TODO: Good styling for tooltip
    const text = props.description.replace(/\n/g, ' ');
    return 'title: ' + text + ' pos: bottom-left; delay: 500'
});

function changed(parameter_name: string, value: number | undefined) {
    emit('changed', parameter_name, value);
}

</script>

<template>
<div class="uk-margin-small">
    <div :uk-tooltip="tooltip"
        v-for="parameter in props.parameters">
        <label class="uk-form-label" :for="parameter.name">{{ parameter.name }}: {{ parameter.value }}</label>
        <input 
            :id="parameter.name"
            class="uk-range" 
            type="range"
            v-model="parameter.value" 
            :min="parameter.min" 
            :max="parameter.max"
            :step="(parameter.max-parameter.min)/20"
            @change="changed(parameter.name, parameter.value)"
        >
    </div>

</div>
</template>

<style lang="css" scoped>
</style>