import path from "node:path";
import { Config } from "@remotion/cli/config";

Config.setEntryPoint("src/index.ts");
Config.overrideWebpackConfig((config) => ({
  ...config,
  resolve: {
    ...config.resolve,
    alias: {
      ...config.resolve?.alias,
      "lecture-registry": path.resolve("src/registry.gen.ts"),
    },
  },
}));
