/* Progressive Prosode Studio Daylight & Footer Watercolor Injection for Subpages */
(function () {
  if (document.querySelector(".window-light-base") || document.querySelector(".prosode-sun-base")) return;
  const body = document.body;
  if (!body) return;

  const base = document.createElement("div");
  base.className = "prosode-sun-base";
  base.setAttribute("aria-hidden", "true");
  base.innerHTML =
    '<div class="prosode-sun-room"></div>' +
    '<svg class="prosode-sun-shadow" viewBox="0 0 1440 1000" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">' +
    '<defs><mask id="pSubMaskA"><rect width="1440" height="1000" fill="white" />' +
    '<polygon points="820,-40 1165,-40 910,350 555,275" fill="black" />' +
    '<polygon points="1215,-40 1520,-40 1325,415 960,360" fill="black" />' +
    '<polygon points="520,320 880,395 615,840 240,745" fill="black" />' +
    '<polygon points="930,405 1295,465 1070,910 665,845" fill="black" />' +
    '</mask></defs><rect width="1440" height="1000" fill="#2D3430" mask="url(#pSubMaskA)" /></svg>' +
    '<svg class="prosode-sun-panes" viewBox="0 0 1440 1000" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">' +
    '<defs><linearGradient id="pSubGradA" x1="100%" y1="0%" x2="18%" y2="95%">' +
    '<stop offset="0%" stop-color="#FFF1D2" stop-opacity="0.86" />' +
    '<stop offset="55%" stop-color="#FFF7E6" stop-opacity="0.46" />' +
    '<stop offset="100%" stop-color="#FFFCF5" stop-opacity="0" />' +
    '</linearGradient></defs>' +
    '<polygon points="820,-40 1165,-40 910,350 555,275" fill="url(#pSubGradA)" />' +
    '<polygon points="1215,-40 1520,-40 1325,415 960,360" fill="url(#pSubGradA)" />' +
    '<polygon points="520,320 880,395 615,840 240,745" fill="url(#pSubGradA)" />' +
    '<polygon points="930,405 1295,465 1070,910 665,845" fill="url(#pSubGradA)" /></svg>';

  const over = document.createElement("div");
  over.className = "prosode-sun-over";
  over.setAttribute("aria-hidden", "true");
  over.innerHTML =
    '<svg class="prosode-sun-over-beams" viewBox="0 0 1440 1000" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">' +
    '<defs><linearGradient id="pSubGradB" x1="100%" y1="0%" x2="22%" y2="92%">' +
    '<stop offset="0%" stop-color="#FFF1D2" stop-opacity="0.70" />' +
    '<stop offset="52%" stop-color="#FFF7E6" stop-opacity="0.32" />' +
    '<stop offset="100%" stop-color="#FFFCF5" stop-opacity="0" />' +
    '</linearGradient></defs>' +
    '<polygon points="820,-40 1165,-40 910,350 555,275" fill="url(#pSubGradB)" />' +
    '<polygon points="1215,-40 1520,-40 1325,415 960,360" fill="url(#pSubGradB)" />' +
    '<polygon points="520,320 880,395 615,840 240,745" fill="url(#pSubGradB)" />' +
    '<polygon points="930,405 1295,465 1070,910 665,845" fill="url(#pSubGradB)" /></svg>' +
    '<svg class="prosode-sun-over-shadow" viewBox="0 0 1440 1000" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">' +
    '<defs><mask id="pSubMaskB"><rect width="1440" height="1000" fill="white" />' +
    '<polygon points="820,-40 1165,-40 910,350 555,275" fill="black" />' +
    '<polygon points="1215,-40 1520,-40 1325,415 960,360" fill="black" />' +
    '<polygon points="520,320 880,395 615,840 240,745" fill="black" />' +
    '<polygon points="930,405 1295,465 1070,910 665,845" fill="black" />' +
    '</mask></defs><rect width="1440" height="1000" fill="#2D3430" mask="url(#pSubMaskB)" /></svg>';

  body.insertBefore(over, body.firstChild);
  body.insertBefore(base, body.firstChild);
})();
