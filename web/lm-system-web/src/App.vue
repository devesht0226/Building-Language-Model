<script setup lang="ts">
import HelloWorld from './components/HelloWorld.vue'
import TheWelcome from './components/TheWelcome.vue'

import UIkit from 'uikit';
import Icons from 'uikit/dist/js/uikit-icons';
UIkit.use(Icons);
</script>

<template>

  <!-- TODO Webis Header -->
  <header>
    <div class="uk-background-secondary global-nav" data-uk-sticky>
      <nav class="uk-navbar-container uk-navbar-transparent uk-container uk-light" data-uk-navbar="mode: click">
          <div class="uk-navbar-left">
              <ul class="uk-navbar-nav">
                  <li>
                      <a href="#"><img alt="Webis logo" class="uk-logo" src="https://assets.webis.de/img/webis-logo.png" /></a>
                  </li>
              </ul>
            
          </div>
      </nav>
    </div>
  </header> 
  <div data-uk-height-viewport="expand: true">
    <main class="uk-section uk-section-default">
        <div class="uk-container">
          <TextIOView />
          <ConfigurationView />
          <APISelector />
        </div>
    </main>
  </div>

  <footer class="uk-section uk-section-muted footer-section">
    <div class="uk-container">
        <div class="uk-grid uk-grid-small uk-margin-top">
            <div class="uk-width-1-5@s">
              <!-- links specific to a service -->
            </div>
            <div class="uk-width-expand uk-visible@s"></div>
            <div>
              &copy; {{ new Date().getFullYear() }} <a href="https://webis.de/">Webis Group</a> <span class="uk-padding-small">&bullet;</span>
              <a href="https://github.com/webis-de"><span data-uk-icon="icon: github; ratio:0.8"></span></a> 
              <a href="https://twitter.com/webis_de"><span data-uk-icon="icon: twitter; ratio:0.9"></span></a> 
              <a href="https://www.youtube.com/webis"><span data-uk-icon="icon: youtube; ratio:0.9"></span></a> <span class="uk-padding-small">&bullet;</span>
              <a href="https://webis.de/people.html">Contact</a> <span class="uk-padding-small">&bullet;</span>
              <a href="https://webis.de/legal.html">Impressum / Terms / Privacy</a>
            </div>
        </div>
    </div>
  </footer>
</template>

<style scoped>
</style>
