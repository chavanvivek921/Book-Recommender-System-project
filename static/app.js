const $ = s => document.querySelector(s);
let ids = [];
try { ids = JSON.parse(localStorage.getItem("leafmark") || "[]"); } catch {}
const shelf = $(".saved");
function refresh() {
  $("#count").textContent = ids.length;
  shelf.href = "/saved?ids=" + ids.join(",");
  document.querySelectorAll("article").forEach(card => {
    card.querySelector("button").setAttribute("aria-pressed", ids.includes(card.dataset.key));
  });
}
refresh();
let timeout;
function notify(message) {
  const box = $("#notice");
  box.textContent = message;
  box.hidden = false;
  clearTimeout(timeout);
  timeout = setTimeout(() => box.hidden = true, 2400);
}
document.querySelectorAll(".save").forEach(button => button.onclick = () => {
  const id = button.closest("article").dataset.key;
  const saved = ids.includes(id);
  if (!saved && ids.length >= 100) return notify("Your shelf holds up to 100 books.");
  const next = saved ? ids.filter(x => x !== id) : [id,...ids];
  try { localStorage.setItem("leafmark", JSON.stringify(next)); }
  catch { return notify("Allow browser storage to save books."); }
  ids = next;
  refresh();
  if (document.body.dataset.page === "saved") location.replace(shelf.href);
  else notify(saved ? "Removed from your shelf" : "Saved to your shelf");
});
document.querySelectorAll(".cover img").forEach(img => {
  const reveal = () => { if (img.naturalWidth > 10) img.classList.add("loaded"); };
  img.onload = reveal;
  if (img.complete) reveal();
});
const field = $("input");
if (field) {
  const menu = $("#suggestions");
  let timer, request;
  function show(open) {
    menu.hidden = !open;
    field.setAttribute("aria-expanded", open);
  }
  field.oninput = () => {
    clearTimeout(timer);
    request?.abort();
    show(false);
    if (!field.value.trim()) return;
    timer = setTimeout(async () => {
      request = new AbortController();
      try {
        const response = await fetch("/search?q=" + encodeURIComponent(field.value),{signal:request.signal});
        const results = await response.json();
        menu.replaceChildren();
        for (const result of results) {
          const link = document.createElement("a");
          link.href = "/recommend?id=" + result.id;
          link.textContent = result.title;
          const author = document.createElement("small");
          author.textContent = result.author;
          link.append(author);
          menu.append(link);
        }
        show(results.length > 0 && document.activeElement === field);
      } catch { show(false); }
    },150);
  };
  document.addEventListener("click",e => { if (!field.form.contains(e.target)) show(false); });
  field.form.addEventListener("keydown",e => {
    if (e.key === "Escape") { show(false); field.focus(); }
    if (!menu.hidden && ["ArrowDown","ArrowUp"].includes(e.key)) {
      e.preventDefault();
      const links = [field,...menu.children];
      const i = links.indexOf(document.activeElement);
      links[(i + (e.key === "ArrowDown" ? 1 : -1) + links.length) % links.length].focus();
    }
  });
}
window.onpageshow = e => { if (e.persisted) location.reload(); };
