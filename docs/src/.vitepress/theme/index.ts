// .vitepress/theme/index.ts
import DefaultTheme from 'vitepress/theme'
import type { Theme as ThemeConfig } from 'vitepress'
import { onMounted } from 'vue'
import 'virtual:mathjax-styles.css';


// __DV_PLUGIN_COMPONENT_IMPORTS__

import { enhanceAppWithTabs } from 'vitepress-plugin-tabs/client'
import { setupBackendComparisons } from './backend-comparison'

import './style.css' // You could setup your own, or else a default will be copied.
import './docstrings.css' // You could setup your own, or else a default will be copied.
import './overrides.css' // You could setup your own, or else a default will be copied.
import './backend-comparison.css'
import './full-source.css'

export const Theme: ThemeConfig = {
  extends: DefaultTheme,
  setup() {
    // Arrange each authored method and its generated programs side by side.
    onMounted(setupBackendComparisons)
  },
  enhanceApp({ app }) {
    enhanceAppWithTabs(app);
    // __DV_PLUGIN_COMPONENT_REGISTRATIONS__
  }
}
export default Theme
