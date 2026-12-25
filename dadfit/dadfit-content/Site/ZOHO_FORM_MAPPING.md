# Zoho CRM form mapping

Where the data from the dadfit.in forms goes. Last updated: 25 Dec 2026.

Both forms post from the visitor's browser to `https://crm.zoho.in/crm/WebToLeadForm` (Zoho CRM, India data centre) and are meant to create a record in the **Leads** module. The site has no backend and keeps no copy.

## 1. Book a free call

- **Pages:** `index.html` (section `#book`) and `contact.html`. The form is written out in both, so change both together.
- **Script:** `js/book-call.js`
- **Zoho web form:** `WebToLeads1166383000000602627`
- **After sending:** Zoho redirects to `https://dadfit.in/contact_success`
- **Find them in Zoho:** Leads, filter by Lead Source = `WebForm-DFSite`

| On the form | Zoho field | Required on the site | Notes |
|---|---|---|---|
| Your name | `Last Name` | Yes | |
| WhatsApp number | `Mobile` | Yes | Indian numbers are saved as 10 digits. Other countries keep the + and code |
| Email | `Email` | Yes | |
| What do you want help with? | `LEADCF2` (fitness goal) | Yes | See the values below |
| Best time to call | `LEADCF1` (long text) | Yes | No field of its own |
| Anything I should know? | `LEADCF1` (long text) | No | |
| Not shown: where they came from | `LEADCF4` (how did you hear about us) | Automatic | See the values below |
| Not shown: company | `Company` | Automatic | Always "Not asked (call form)" |
| Not shown: lead source | `Lead Source` | Automatic | Always `WebForm-DFSite` |

### What LEADCF1 looks like

Lines with no data are left out.

```
FREE CALL REQUEST
Best time: Weekday evening
Note: Two kids, knee pain
Assessment score: 5/10
What stopped them before: No time, life gets in the way
utm_source: instagram
utm_medium: paid
utm_campaign: campaign-name
utm_content: ad-name
utm_term: keyword
Came from: https://www.instagram.com/
```

The two assessment lines appear only if the person took the assessment earlier in the same browser tab.

### LEADCF2 values

| Visitor sees | Saved in Zoho |
|---|---|
| Losing fat | Lose fat and feel confident |
| Getting stronger | Build strength and muscle |
| Health and energy | Improve overall health and energy |
| Staying consistent | Maintain fitness during busy seasons |
| Not sure where to start | Get fit but unsure where to start |
| Something else | Other |

### LEADCF4 values

Worked out from `utm_source` and the site they came from. The first match wins.

| If it contains | Saved in Zoho |
|---|---|
| instagram, ig | Instagram |
| facebook, fb, meta | Facebook |
| youtube, youtu.be | YouTube |
| chatgpt, openai, claude, perplexity, gemini, copilot | AI Suggested |
| google | Google Search |
| anything else, or nothing | Others |

### Fields the old form filled, no longer sent

| Zoho field | What it was |
|---|---|
| `LEADCF52` | Age |
| `LEADCF51` | Number of kids |
| `LEADCF53` | Readiness, 1 to 10 |
| `LEADCF3` | Training days per week |

Age and Kids are marked mandatory in the Zoho web form export (`CRM_webform.html`). If Zoho rejects bookings, make them optional there.

## 2. Assessment

- **Page:** `assessment.html` (the script is inside the page)
- **Zoho web form:** `WebToLeads1166383000001228034`
- **After sending:** the visitor stays on the page and sees the results

| On the page | Zoho field | Required on the site |
|---|---|---|
| Your name | `Last Name` | Yes |
| Email address | `Email` | Yes |
| Mobile number | `Mobile` | No |
| Score and all 15 answers, as one block of text | `LEADCF5` | Q1 to Q14 yes, Q15 no |

It sends no Lead Source or ad details. The lead is sent only when the person clicks "See my results", so people who stop halfway are not saved.

Someone who takes the assessment and then books a call is sent to Zoho twice, which can create two leads. Match them by email.

## Changing things safely

- Do not edit or remove the hidden fields `xnQsjsdp`, `xmIwtLD`, `actionType` or `aG9uZXlwb3Q`. Zoho uses them to accept the form.
- The saved values for `LEADCF2` and `LEADCF4` should match the picklist options in Zoho exactly. Change both sides together.
- To give "Best time to call" its own field: create it in Zoho, add it to the web form, then use its `LEADCF` name on the `cf-time` dropdown in both pages.
- If `BOOKING_URL` is set in `js/book-call.js`, the call form is replaced by a calendar link and nothing in section 1 is sent to Zoho.

## Still to check

- [ ] A real test booking shows up in Leads
- [ ] Zoho sends a notification for new leads
