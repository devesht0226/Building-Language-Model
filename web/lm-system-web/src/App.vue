<script setup lang="ts">
import TextIOView from './components/TextIOView.vue'
import ConfigurationView from './components/ConfigurationView.vue'

import UIkit from 'uikit'
import Icons from 'uikit/dist/js/uikit-icons'
UIkit.use(Icons)

import { ref } from 'vue'
import { server } from './settings'
import type { Ref } from 'vue'
import type {
  Element,
  ModelConfiguration,
  TokenizerConfiguration,
  Parameter,
  LLMElements,
} from './configurationTypes'

const selectedConfiguration = ref('')
const selectedStrategy = ref('')
const selectedSmoothing = ref('')
const parameters: Ref<Parameter[]> = ref([])
</script>

<template>
  <!-- Webis Header -->
  <header>
    <div class="uk-background-secondary global-nav" data-uk-sticky>
      <nav
        class="uk-navbar-container uk-navbar-transparent uk-container uk-light"
        data-uk-navbar="mode: click"
      >
        <div class="uk-navbar-left">
          <ul class="uk-navbar-nav">
            <li>
              <a href="#"
                ><img
                  alt="Webis logo"
                  class="uk-logo"
                  src="https://assets.webis.de/img/webis-logo.png"
                />
                Webis Language Model Playground</a
              >
            </li>
          </ul>
        </div>
        <div class="uk-navbar-right">
          <div class="uk-inline">
            <span class="uk-icon" uk-icon="icon: server" />
            &nbsp;
            {{ server }}
          </div>
        </div>
      </nav>
    </div>
  </header>

  <div data-uk-height-viewport="expand: true">
    <main class="uk-section uk-section-default">
      <div class="uk-container extra-margin-top">
        <ConfigurationView
          @newParameters="(newParameters) => (parameters = newParameters)"
          @newSelectedConfiguration="
            (newSelectedConfiguration) => (selectedConfiguration = newSelectedConfiguration)
          "
          @newSelectedStrategy="(newSelectedStrategy) => (selectedStrategy = newSelectedStrategy)"
          @newSelectedSmoothing="
            (newSelectedSmoothing) => (selectedSmoothing = newSelectedSmoothing)
          "
        />
        <TextIOView
          :parameters="parameters"
          :selectedConfiguration="selectedConfiguration"
          :selectedStrategy="selectedStrategy"
          :selectedSmoothing="selectedSmoothing"
        />
      </div>
    </main>
  </div>

  <!-- Webis footer -->
  <footer class="uk-section uk-section-muted footer-section">
    <div class="uk-container">
      <div class="uk-grid uk-grid-small uk-margin-top">
        <div class="uk-width-1-5@s">
          <!-- links specific to a service -->
        </div>
        <div class="uk-width-expand uk-visible@s"></div>
        <div>
          &copy; {{ new Date().getFullYear() }} <a href="https://webis.de/">Webis Group</a>
          <span class="uk-padding-small">&bullet;</span>
          <a href="https://github.com/webis-de"
            ><span data-uk-icon="icon: github; ratio:0.8"></span
          ></a>
          <a href="https://twitter.com/webis_de"
            ><span data-uk-icon="icon: twitter; ratio:0.9"></span
          ></a>
          <a href="https://www.youtube.com/webis"
            ><span data-uk-icon="icon: youtube; ratio:0.9"></span
          ></a>
          <span class="uk-padding-small">&bullet;</span>
          <a href="https://webis.de/people.html">Contact</a>
          <span class="uk-padding-small">&bullet;</span>
          <a href="https://webis.de/legal.html">Impressum / Terms / Privacy</a>
        </div>
      </div>
    </div>
  </footer>
</template>

<style scoped>
.extra-margin-top {
  margin-top: 10px;
}
</style>
