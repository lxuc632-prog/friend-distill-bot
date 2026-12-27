const state = {
  sessionId: null,
  friendName: "",
  rightSideIs: "me",
  bubbleFixes: {},
  companionMode: false,
  activeFeedbackTurn: null,
  activeVerdict: "dislike",
  sending: false,
};

const $ = (id) => document.getElementById(id);

async function safeJson(res) {
  const text = await res.text();
  try {
    return JSON.parse(text);
  } catch {
    return { detail: text ? `服务器暂时不可用（HTTP ${res.status}）` : `请求失败（HTTP ${res.status}）` };
  }
}

function showView(viewId) {
  document.querySelectorAll(".view").forEach((el) => el.classList.remove("active"));
  $(viewId).classList.add("active");
}

function showHomeGuide(which) {
  ["guide-video", "guide-shots", "guide-text"].forEach((id) => $(id).classList.add("hidden"));
  $(which).classList.remove("hidden");
  $("home-error").classList.add("hidden");
}

$("btn-choose-video").addEventListener("click", () => showHomeGuide("guide-video"));
$("btn-choose-shots").addEventListener("click", () => showHomeGuide("guide-shots"));
$("btn-choose-text").addEventListener("click", () => showHomeGuide("guide-text"));

async function uploadPayload(formData) {
  $("home-error").classList.add("hidden");
  try {
    const res = await fetch("/api/sessions/upload", { method: "POST", body: formData });
    const data = await safeJson(res);
    if (!res.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : "上传失败，请重试。");
    }
    state.sessionId = data.session_id;
    state.bubbleFixes = {};
    renderConfirmView(data);
    showView("view-confirm");
  } catch (err) {
    $("home-error").textContent = err.message || "网络异常，请稍后重试。";
    $("home-error").classList.remove("hidden");
  }
}

$("input-video").addEventListener("change", (e) => {
  if (!e.target.files.length) return;
  const fd = new FormData();
  fd.append("input_mode", "video");
  fd.append("files", e.target.files[0]);
  e.target.value = "";
  uploadPayload(fd);
});

$("input-shots").addEventListener("change", (e) => {
  if (!e.target.files.length) return;
  const fd = new FormData();
  fd.append("input_mode", "screenshots");
  Array.from(e.target.files).forEach((f) => fd.append("files", f));
  e.target.value = "";
  uploadPayload(fd);
});

$("input-text-file").addEventListener("change", (e) => {
  if (!e.target.files.length) return;
  const fd = new FormData();
  fd.append("input_mode", "text");
  fd.append("files", e.target.files[0]);
  e.target.value = "";
  uploadPayload(fd);
});

$("btn-upload-text").addEventListener("click", () => {
  const txt = $("input-pasted-text").value.trim();
  if (!txt) {
    $("home-error").textContent = "请先粘贴文字记录，或选择一个文字文件。";
    $("home-error").classList.remove("hidden");
    return;
  }
  const fd = new FormData();
  fd.append("input_mode", "text");
  fd.append("pasted_text", txt);
  uploadPayload(fd);
});

function renderConfirmView(data) {
  $("input-friend-name").value = data.inferred_friend_name || "";
  $("confirm-error").classList.add("hidden");

  const warnEl = $("confirm-warnings");
  warnEl.innerHTML = "";
  (data.warnings || []).forEach((w) => {
    const div = document.createElement("div");
    div.className = "warn-item";
    div.textContent = w;
    warnEl.appendChild(div);
  });

  const preview = $("bubble-preview");
  preview.innerHTML = "";
  const sample = [];
  const maxLen = Math.max((data.preview_left || []).length, (data.preview_right || []).length);
  for (let i = 0; i < maxLen; i++) {
    if (data.preview_left[i]) sample.push({ side: "left", text: data.preview_left[i].text });
    if (data.preview_right[i]) sample.push({ side: "right", text: data.preview_right[i].text });
  }
  if (!sample.length) {
    preview.textContent = "暂时没有读到清晰的文字气泡。";
  } else {
    sample.forEach((item) => {
      const b = document.createElement("div");
      b.className = `mini-bubble ${item.side}`;
      b.textContent = item.text;
      preview.appendChild(b);
    });
  }

  const uncCard = $("uncertain-card");
  const uncList = $("uncertain-list");
  uncList.innerHTML = "";
  if (data.uncertain_bubbles && data.uncertain_bubbles.length) {
    uncCard.classList.remove("hidden");
    data.uncertain_bubbles.forEach((m) => {
      const row = document.createElement("div");
      row.className = "bubble-edit-row";
      row.innerHTML = `<div>${escapeHtml(m.text)}</div>
        <div class="bubble-edit-actions">
          <button class="btn-outline" data-mid="${m.id}" data-act="user">这句是我说的</button>
          <button class="btn-outline" data-mid="${m.id}" data-act="friend">这句是对方说的</button>
          <button class="btn-outline" data-mid="${m.id}" data-act="not_chat">这不是聊天内容</button>
        </div>`;
      row.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.bubbleFixes[btn.dataset.mid] = btn.dataset.act;
          row.style.opacity = "0.55";
        });
      });
      uncList.appendChild(row);
    });
  } else {
    uncCard.classList.add("hidden");
  }
}

document.querySelectorAll(".side-choices .choice-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".side-choices .choice-btn").forEach((b) => b.classList.remove("selected"));
    btn.classList.add("selected");
    state.rightSideIs = btn.dataset.side;
  });
});

$("btn-back-home").addEventListener("click", () => showView("view-home"));

$("btn-generate").addEventListener("click", async () => {
  $("confirm-error").classList.add("hidden");
  const friendName = $("input-friend-name").value.trim();
  const consent = $("input-consent").checked;

  if (!friendName) {
    $("confirm-error").textContent = "请先填一下这位朋友的称呼。";
    $("confirm-error").classList.remove("hidden");
    return;
  }
  if (!consent) {
    $("confirm-error").textContent = "请先勾选「我知道，只给我自己用」。";
    $("confirm-error").classList.remove("hidden");
    return;
  }

  try {
    const confirmRes = await fetch(`/api/sessions/${state.sessionId}/confirm-identity`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        friend_name: friendName,
        right_side_is: state.rightSideIs,
        consent_personal_only: consent,
        bubble_fixes: state.bubbleFixes,
      }),
    });
    const confirmData = await safeJson(confirmRes);
    if (!confirmRes.ok) {
      $("confirm-error").textContent =
        (typeof confirmData.detail === "string" && confirmData.detail) ||
        "这条记录已过期或服务器刚重启，请返回首页重新上传。";
      $("confirm-error").classList.remove("hidden");
      return;
    }
    if (!confirmData.can_generate) {
      const firstBlocking = (confirmData.issues || []).find((i) => i.blocking);
      $("confirm-error").textContent = firstBlocking ? firstBlocking.message : "请先完成确认再继续。";
      $("confirm-error").classList.remove("hidden");
      return;
    }

    state.friendName = friendName;
    showView("view-progress");
    animateProgress();

    const genRes = await fetch(`/api/sessions/${state.sessionId}/generate`, { method: "POST" });
    const genData = await safeJson(genRes);
    if (!genRes.ok) {
      showView("view-confirm");
      $("confirm-error").textContent =
        (genData.detail && genData.detail.message) ||
        (typeof genData.detail === "string" ? genData.detail : "这次没做成，请再试一次。");
      $("confirm-error").classList.remove("hidden");
      return;
    }

    $("chat-friend-name").textContent = genData.friend_name;
    const noticesEl = $("chat-notices");
    if (genData.notices && genData.notices.length) {
      noticesEl.textContent = genData.notices.join(" ");
      noticesEl.classList.remove("hidden");
    } else {
      noticesEl.classList.add("hidden");
    }
    $("chat-messages").innerHTML = "";
    showView("view-chat");
  } catch (err) {
    showView("view-confirm");
    $("confirm-error").textContent = "网络开小差了，请再点一次继续。";
    $("confirm-error").classList.remove("hidden");
  }
});

function animateProgress() {
  const labels = [
    "正在看你上传的聊天",
    "正在分清哪些是你说的，哪些是对方说的",
    "正在了解对方平时怎么回你",
    "正在准备对话",
  ];
  labels.forEach((lbl, idx) => {
    setTimeout(() => {
      $("progress-title").textContent = lbl;
      for (let i = 1; i <= 4; i++) {
        $(`pstep-${i}`).classList.toggle("active", i <= idx + 1);
      }
    }, idx * 200);
  });
}

$("chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (state.sending) return;
  const text = $("chat-input").value.trim();
  if (!text) return;

  state.sending = true;
  const sendBtn = $("chat-form").querySelector(".btn-send");
  if (sendBtn) sendBtn.disabled = true;

  $("chat-input").value = "";
  appendMessage("user", text);
  const typingRow = appendTypingIndicator();

  try {
    const res = await fetch(`/api/bots/${state.sessionId}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, companion_mode: state.companionMode }),
    });
    const data = await safeJson(res);
    typingRow.remove();

    if (res.ok && data.turn) {
      appendMessage("friend", data.turn.bot_reply, data.turn);
      if (data.offer_companion_toggle && data.companion_note) {
        $("companion-banner-text").textContent = data.companion_note;
        $("companion-banner").classList.remove("hidden");
      }
    } else if (res.status === 404) {
      appendMessage("friend", "（免费服务器休眠重启过，刚才的对话已清空，刷新页面重新上传即可继续聊）");
    } else {
      const msg = typeof data.detail === "string" ? data.detail : `请求失败（HTTP ${res.status}）`;
      appendMessage("friend", `（发送失败：${msg}）`);
    }
  } catch (err) {
    typingRow.remove();
    appendMessage("friend", "（网络超时或服务器正在唤醒，等几秒再发一次试试）");
  } finally {
    state.sending = false;
    if (sendBtn) sendBtn.disabled = false;
    $("chat-input").focus();
  }
});

function appendTypingIndicator() {
  const wrap = $("chat-messages");
  const row = document.createElement("div");
  row.className = "msg-row friend";
  const bubble = document.createElement("div");
  bubble.className = "msg-bubble typing";
  bubble.textContent = "对方正在输入...";
  row.appendChild(bubble);
  wrap.appendChild(row);
  wrap.scrollTop = wrap.scrollHeight;
  return row;
}

$("btn-toggle-companion").addEventListener("click", () => {
  state.companionMode = !state.companionMode;
  $("chat-mode-badge").classList.toggle("hidden", !state.companionMode);
  $("companion-banner").classList.add("hidden");
});

function appendMessage(role, text, turnObj = null) {
  const wrap = $("chat-messages");
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.textContent = text;
  row.appendChild(bubble);

  if (role === "friend" && turnObj) {
    bubble.addEventListener("click", () => openFeedbackModal(turnObj));
    const hint = document.createElement("div");
    hint.className = "msg-hint";
    hint.textContent = "点这句可标记像或不像";
    row.appendChild(hint);
  }
  wrap.appendChild(row);
  wrap.scrollTop = wrap.scrollHeight;
}

function openFeedbackModal(turnObj) {
  state.activeFeedbackTurn = turnObj;
  state.activeVerdict = "dislike";
  $("fb-quote").textContent = `他说：「${turnObj.bot_reply}」`;
  $("fb-expected").value = "";
  $("fb-comparisons").classList.add("hidden");
  $("fb-reasons-wrap").classList.remove("hidden");
  document.querySelectorAll(".verdict-row .choice-btn").forEach((b) => {
    b.classList.toggle("selected", b.dataset.verdict === "dislike");
  });
  document.querySelectorAll("#fb-reasons-wrap input[type=checkbox]").forEach((c) => (c.checked = false));
  $("modal-feedback").classList.remove("hidden");
}

document.querySelectorAll(".verdict-row .choice-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".verdict-row .choice-btn").forEach((b) => b.classList.remove("selected"));
    btn.classList.add("selected");
    state.activeVerdict = btn.dataset.verdict;
    $("fb-reasons-wrap").classList.toggle("hidden", state.activeVerdict === "like");
  });
});

$("btn-close-feedback").addEventListener("click", () => $("modal-feedback").classList.add("hidden"));

$("btn-open-feedback-tip").addEventListener("click", () => {
  alert("直接点击聊天里对方的任意一条回复，就能标记「像 / 不像」并帮它改得更像。");
});

$("btn-submit-feedback").addEventListener("click", async () => {
  if (!state.activeFeedbackTurn) return;
  const reasons = Array.from(
    document.querySelectorAll("#fb-reasons-wrap input[type=checkbox]:checked")
  ).map((c) => c.value);
  const expected = $("fb-expected").value.trim() || null;

  try {
    const res = await fetch(`/api/bots/${state.sessionId}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        turn_id: state.activeFeedbackTurn.turn_id,
        verdict: state.activeVerdict,
        reasons,
        expected_reply: expected,
      }),
    });
    const data = await safeJson(res);
    if (res.ok) {
      if (data.revised_turn) {
        appendMessage("friend", `（改完后）${data.revised_turn.bot_reply}`, data.revised_turn);
      }
      if (data.comparisons && data.comparisons.length) {
        const box = $("fb-comparisons");
        box.innerHTML =
          "<strong>相近记录对照：</strong>" +
          data.comparisons
            .map((c) => `<div style="margin-top:6px;">${escapeHtml(c.real_history)}</div>`)
            .join("");
        box.classList.remove("hidden");
      } else {
        $("modal-feedback").classList.add("hidden");
      }
    } else {
      alert(typeof data.detail === "string" ? data.detail : "提交反馈失败，请重试。");
    }
  } catch {
    alert("网络异常，反馈未提交成功。");
  }
});

// 生成后修改任意气泡说话人
$("btn-open-bubbles").addEventListener("click", async () => {
  try {
    const res = await fetch(`/api/bots/${state.sessionId}/messages?limit=60`);
    const data = await safeJson(res);
    if (!res.ok) {
      alert("暂时无法读取聊天记录，可能服务器刚休眠重启，刷新重新上传即可。");
      return;
    }
    const list = $("all-bubbles-list");
    list.innerHTML = "";
    (data.messages || []).forEach((m) => {
      const row = document.createElement("div");
      row.className = "bubble-edit-row";
      const who = m.speaker === "user" ? "我" : state.friendName || "对方";
      row.innerHTML = `<div><strong>[${escapeHtml(who)}]</strong> ${escapeHtml(m.text)}</div>
        <div class="bubble-edit-actions">
          <button class="btn-outline" data-sp="user">是我说的</button>
          <button class="btn-outline" data-sp="friend">是对方说的</button>
          <button class="btn-outline" data-act="delete">删掉这句</button>
        </div>`;
      row.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const payload = btn.dataset.act
            ? { action: btn.dataset.act }
            : { speaker: btn.dataset.sp };
          await fetch(`/api/bots/${state.sessionId}/messages/${m.id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          row.style.background = "#e9f9f0";
        });
      });
      list.appendChild(row);
    });
    $("modal-bubbles").classList.remove("hidden");
  } catch {
    alert("网络异常，请稍后再试。");
  }
});

$("btn-close-bubbles").addEventListener("click", () => $("modal-bubbles").classList.add("hidden"));

$("btn-delete-bot").addEventListener("click", async () => {
  if (!confirm("确定要删除已上传的聊天记录和这个对话吗？删除后无法恢复。")) return;
  try {
    await fetch(`/api/bots/${state.sessionId}`, { method: "DELETE" });
  } catch {
    // Even if server already restarted, still reset local UI cleanly
  }
  state.sessionId = null;
  showView("view-home");
});

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}
