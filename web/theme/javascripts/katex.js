// arithmatex（generic 模式）把公式输出成 \( \) 和 \[ \]，这里交给 KaTeX 渲染。
// navigation.instant 下每次切页都会触发 document$，所以每页重新渲染一次。
document$.subscribe(({ body }) => {
  renderMathInElement(body, {
    delimiters: [
      { left: "\\[", right: "\\]", display: true },
      { left: "\\(", right: "\\)", display: false },
    ],
    throwOnError: false,
  });
});
