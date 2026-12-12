// Use TypeScript directly so the build also works without optional esbuild binaries.
import {build} from "vite"
import ts from "typescript"
await build({
  configFile:false,
  esbuild:false,
  build:{minify:false,cssMinify:false,target:"esnext"},
  plugins:[{
    name:"typescript-jsx",
    enforce:"pre",
    transform(source,id){
      if(id.includes("node_modules") && source.includes("process.env.NODE_ENV"))
        return source.replaceAll("process.env.NODE_ENV", '"production"')
      if(!id.endsWith(".tsx")) return
      return ts.transpileModule(source,{compilerOptions:{
        jsx:ts.JsxEmit.ReactJSX, target:ts.ScriptTarget.ES2022, module:ts.ModuleKind.ESNext
      }}).outputText
    }
  }]
})
