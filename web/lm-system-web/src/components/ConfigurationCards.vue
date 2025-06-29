<script setup lang="ts">
import { computed, ref } from 'vue';
import type { Element, ModelConfiguration, TokenizerConfiguration } from '../configurationTypes';

defineEmits(['selected'])
const props = defineProps<{
  configuration: ModelConfiguration
  state: string
}>();
const forbiddenKeys = ['name', 'trained_model_name', 'trained_tokenizer_name', 'model_type', 'dataset_name', 'tokenizer_type'];

</script>

<template>
<div>
    <div 
      class="uk-card uk-card-hover uk-card-body uk-card-default uk-card-small"
      @click="$emit('selected', props.configuration.name)">
      <div v-if="props.state === 'selected'" class="uk-card-badge uk-label">Selected</div>
        <div>
          <div>
            Model:<strong>{{ props.configuration.model_type }}</strong>
          </div>
          <div>
            Dataset:<strong>{{ props.configuration.dataset_name }}</strong>
          </div>
          <div>
            Tokenizer:<strong>{{ props.configuration.tokenizer_type }}</strong>
          </div>
        </div>
        <div class="uk-margin-small"></div>
        <div v-for="(value, key) in props.configuration">
          <div v-if="!forbiddenKeys.includes(key)">
            {{ key }}:<strong>{{ value }}</strong>
          </div>
        </div>
    </div>
</div>
</template>

<style lang="css" scoped>
</style>